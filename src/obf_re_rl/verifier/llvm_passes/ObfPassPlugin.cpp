// SPDX-License-Identifier: Apache-2.0
//
// obf-re-rl Blue Level-2 LLVM-18 New-Pass-Manager Obfuscation Plugin (v0.4.0).
//
// Clean-room, self-contained C++17 LLVM-18 plugin compiled via:
//   clang++-18 -O2 -shared -fPIC -Wall -Wextra -Wno-unused-parameter \
//     $(llvm-config-18 --cxxflags) ObfPassPlugin.cpp -o libObfPass.so
//
// Loaded via clang-18 `-fpass-plugin=...` with environment variables:
//   OBF_PASS_PIPELINE        : post-O2 (or single-stage) comma-separated passes
//   OBF_PASS_PIPELINE_PRE_O2 : optional pre-O2 passes (dual_stage)
//   OBF_PASS_STAGE           : optimizer_last (default) | post_o2 | pre_o2 | dual_stage
//   OBF_PASS_SEED            : uint64 deterministic PRNG seed
//   OBF_PASS_PROFILE_OUT     : optional JSON CFG telemetry output path
//   OBF_PASS_VERBOSE         : non-zero enables stderr pass edit counts
//
// Also registers `obf-mba-sub`, `obf-const-enc`, `obf-bcf`, `obf-cff`,
// `obf-ind-br`, `obf-bb-split`, `obf-inst-sub`, `obf-opaque-loop`,
// `obf-stack-alias`, and `obf-cfg-profile` for `opt-18 -load-pass-plugin=...`.
//
// All 9 passes are strictly thread-safe (zero mutable global state),
// ASan/UBSan/TSan-clean (zero nsw/nuw/exact poison flags on generated math),
// and preserve exact x86-64 ELF hygiene (zero RELA/TEXTREL/INIT_ARRAY).

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {

constexpr const char *kPluginVersion = "0.4.0";

// ---------------------------------------------------------------------------
// Deterministic splitmix64 PRNG, strict parsers (no exceptions), & helpers
// ---------------------------------------------------------------------------

struct Rng {
  uint64_t State;
  explicit Rng(uint64_t Seed) : State(Seed) {}

  uint64_t next() {
    uint64_t Z = (State += 0x9e3779b97f4a7c15ULL);
    Z = (Z ^ (Z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    Z = (Z ^ (Z >> 27)) * 0x94d049bb133111ebULL;
    return Z ^ (Z >> 31);
  }

  double unit() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  uint64_t below(uint64_t N) { return N ? next() % N : 0; }
  bool chance(double P) { return P >= 1.0 || (P > 0.0 && unit() < P); }

  template <typename VecT> void shuffle(VecT &V) {
    if (V.size() < 2)
      return;
    for (size_t I = V.size() - 1; I > 0; --I) {
      size_t J = static_cast<size_t>(below(static_cast<uint64_t>(I + 1)));
      std::swap(V[I], V[J]);
    }
  }
};

uint64_t fnv1a(StringRef S, uint64_t H = 14695981039346656037ULL) {
  for (unsigned char C : S) {
    H ^= C;
    H *= 1099511628211ULL;
  }
  return H;
}

std::string asciiLower(StringRef S) {
  std::string Out;
  Out.reserve(S.size());
  for (unsigned char C : S) {
    if (C >= 'A' && C <= 'Z')
      Out.push_back(static_cast<char>(C - 'A' + 'a'));
    else
      Out.push_back(static_cast<char>(C));
  }
  return Out;
}

bool parseU64(StringRef Raw, uint64_t &Out) {
  StringRef S = Raw.trim();
  if (S.empty())
    return false;
  if (!std::isdigit(static_cast<unsigned char>(S[0])))
    return false;

  int Base = 10;
  StringRef Digits = S;
  if (S.size() >= 2 && S[0] == '0' && (S[1] == 'x' || S[1] == 'X')) {
    Base = 16;
    Digits = S.substr(2);
    if (Digits.empty() || !std::isxdigit(static_cast<unsigned char>(Digits[0])))
      return false;
  }

  std::string Buf = Digits.str();
  errno = 0;
  char *End = nullptr;
  unsigned long long V = std::strtoull(Buf.c_str(), &End, Base);
  if (End == Buf.c_str() || *End != '\0' || errno == ERANGE)
    return false;
  Out = static_cast<uint64_t>(V);
  return true;
}

inline uint64_t maskForWidth(unsigned W) {
  return (W >= 64) ? ~0ULL : ((1ULL << W) - 1ULL);
}

// Exact modular inverse of odd A modulo 2^W via Newton-Raphson lifting.
inline uint64_t modInv2W(uint64_t A, unsigned W) {
  assert((A & 1ULL) == 1ULL && "modInv2W requires odd operand");
  uint64_t Inv = A;
  for (int I = 0; I < 6; ++I)
    Inv *= (2ULL - A * Inv);
  return Inv & maskForWidth(W);
}

struct PassSpec {
  std::string Name;
  std::map<std::string, std::string> Params;

  double getDouble(const char *Key, double DefaultVal) const {
    auto It = Params.find(Key);
    if (It == Params.end())
      return DefaultVal;
    StringRef Trimmed = StringRef(It->second).trim();
    if (Trimmed.empty())
      return DefaultVal;
    std::string Buf = Trimmed.str();
    errno = 0;
    char *End = nullptr;
    double V = std::strtod(Buf.c_str(), &End);
    if (End == Buf.c_str() || *End != '\0' || errno == ERANGE || !std::isfinite(V))
      return DefaultVal;
    return V;
  }

  uint64_t getU64(const char *Key, uint64_t DefaultVal) const {
    auto It = Params.find(Key);
    if (It == Params.end())
      return DefaultVal;
    uint64_t V = 0;
    return parseU64(It->second, V) ? V : DefaultVal;
  }

  unsigned getU32Clamped(const char *Key, uint64_t DefaultVal, uint64_t Lo, uint64_t Hi) const {
    uint64_t V = getU64(Key, DefaultVal);
    return static_cast<unsigned>(std::clamp<uint64_t>(V, Lo, Hi));
  }

  bool getBool(const char *Key, bool DefaultVal) const {
    auto It = Params.find(Key);
    if (It == Params.end())
      return DefaultVal;
    std::string V = asciiLower(StringRef(It->second).trim());
    if (V == "1" || V == "true" || V == "yes")
      return true;
    if (V == "0" || V == "false" || V == "no")
      return false;
    uint64_t Num = 0;
    if (parseU64(V, Num))
      return Num != 0;
    return DefaultVal;
  }

  std::string getStr(const char *Key, const char *DefaultVal) const {
    auto It = Params.find(Key);
    return It == Params.end() ? std::string(DefaultVal) : StringRef(It->second).trim().str();
  }

  std::string getLowerStr(const char *Key, const char *DefaultVal) const {
    auto It = Params.find(Key);
    if (It == Params.end())
      return asciiLower(DefaultVal);
    return asciiLower(StringRef(It->second).trim());
  }
};

std::string normalizeRawName(StringRef Raw) {
  std::string S = asciiLower(Raw.trim());
  for (char &C : S) {
    if (C == '-')
      C = '_';
  }
  if (StringRef(S).starts_with("obf_"))
    S = S.substr(4);
  return S;
}

std::string canonicalPassName(StringRef Raw) {
  std::string S = normalizeRawName(Raw);
  if (S == "mba_sub" || S == "mba" || S == "mbasub")
    return "mba_sub";
  if (S == "const_enc" || S == "constenc" || S == "const")
    return "const_enc";
  if (S == "bcf" || S == "bogus" || S == "bogus_cf")
    return "bcf";
  if (S == "cff" || S == "flatten" || S == "fla")
    return "cff";
  if (S == "ind_br" || S == "indbr" || S == "indirect_br" || S == "indirect_branch")
    return "ind_br";
  if (S == "bb_split" || S == "bbsplit" || S == "split_bb" || S == "block_split")
    return "bb_split";
  if (S == "inst_sub" || S == "instsub" || S == "sub_inst")
    return "inst_sub";
  if (S == "opaque_loop" || S == "opaqueloop" || S == "decoy_loop")
    return "opaque_loop";
  if (S == "stack_alias" || S == "stackalias" || S == "alias" || S == "ptr_alias")
    return "stack_alias";
  return "";
}

bool splitPassNameAndArgs(StringRef Text, StringRef &NameOut, StringRef &RestOut, char &SepOut) {
  Text = Text.trim();
  NameOut = Text;
  RestOut = "";
  SepOut = ':';
  size_t Lt = Text.find('<');
  if (Lt != StringRef::npos && Text.ends_with(">")) {
    NameOut = Text.substr(0, Lt);
    RestOut = Text.substr(Lt + 1, Text.size() - Lt - 2);
    SepOut = ';';
    return true;
  }
  auto Split = Text.split(':');
  NameOut = Split.first;
  RestOut = Split.second;
  return true;
}

void parseParamPairs(StringRef Rest, char Sep, std::map<std::string, std::string> &Params) {
  while (!Rest.empty()) {
    auto Part = Rest.split(Sep);
    StringRef KV = Part.first.trim();
    Rest = Part.second;
    if (KV.empty())
      continue;
    size_t EqPos = KV.find('=');
    if (EqPos == StringRef::npos)
      continue; // Ignore bare tokens without '='
    std::string K = asciiLower(KV.substr(0, EqPos).trim());
    std::string V = KV.substr(EqPos + 1).trim().str();
    if (!K.empty())
      Params[std::move(K)] = std::move(V);
  }
}

// Parses either "name:k=v:k=v" (env format) or "name<k=v;k=v>" (opt format).
bool parsePassSpec(StringRef Text, PassSpec &Out, std::string &Err) {
  StringRef Name;
  StringRef Rest;
  char Sep = ':';
  splitPassNameAndArgs(Text, Name, Rest, Sep);
  Out.Name = canonicalPassName(Name);
  if (Out.Name.empty()) {
    Err = ("unknown obfuscation pass '" + Name.trim() + "'").str();
    return false;
  }
  Out.Params.clear();
  parseParamPairs(Rest, Sep, Out.Params);
  return true;
}

bool parsePipelineString(StringRef Text, std::vector<PassSpec> &Out, std::string &Err) {
  while (!Text.trim().empty()) {
    auto Part = Text.split(',');
    Text = Part.second;
    if (Part.first.trim().empty())
      continue;
    PassSpec Spec;
    if (!parsePassSpec(Part.first, Spec, Err))
      return false;
    Out.push_back(std::move(Spec));
  }
  return true;
}

bool isVerbose() {
  const char *V = std::getenv("OBF_PASS_VERBOSE");
  return V && *V && *V != '0';
}

uint64_t loadEnvSeed() {
  const char *SeedStr = std::getenv("OBF_PASS_SEED");
  uint64_t Seed = 0;
  if (SeedStr && *SeedStr)
    parseU64(SeedStr, Seed);
  return Seed;
}

std::string getEnvStage() {
  const char *St = std::getenv("OBF_PASS_STAGE");
  if (!St || !*St)
    return "optimizer_last";
  return asciiLower(StringRef(St).trim());
}

std::vector<PassSpec> loadEnvPipelineFromVar(const char *VarName) {
  const char *PipeStr = std::getenv(VarName);
  if (!PipeStr || !*PipeStr)
    return {};
  std::vector<PassSpec> Specs;
  std::string Err;
  if (!parsePipelineString(PipeStr, Specs, Err)) {
    errs() << "[ObfPassPlugin] invalid " << VarName << ": " << Err << "\n";
    report_fatal_error(StringRef(Err));
  }
  return Specs;
}

// ---------------------------------------------------------------------------
// Metadata scaffolding tagging (!obf.gen), region helpers, & pipeline context
// ---------------------------------------------------------------------------

inline bool isObfGenerated(const Instruction *I) {
  return I && I->getMetadata("obf.gen") != nullptr;
}

inline void markObfGen(Instruction *I) {
  if (I)
    I->setMetadata("obf.gen", MDNode::get(I->getContext(), {}));
}

struct ObfGenTagger {
  BasicBlock *BB = nullptr;
  Instruction *Prev = nullptr;
  Instruction *EndMarker = nullptr;

  explicit ObfGenTagger(Instruction *InsertPt) {
    if (InsertPt) {
      BB = InsertPt->getParent();
      Prev = InsertPt->getPrevNode();
      EndMarker = InsertPt;
    }
  }

  explicit ObfGenTagger(BasicBlock *TargetBB) {
    if (TargetBB) {
      BB = TargetBB;
      Prev = TargetBB->empty() ? nullptr : &TargetBB->back();
      EndMarker = nullptr;
    }
  }

  void finish() const {
    if (!BB || BB->empty())
      return;
    Instruction *Cur = Prev ? Prev->getNextNode() : &BB->front();
    while (Cur && Cur != EndMarker) {
      markObfGen(Cur);
      Cur = Cur->getNextNode();
    }
  }
};

struct PassRunContext {
  uint64_t GlobalSeed = 0;
  bool MultiPassHeavy = false; // true only when total pipeline steps >= 4
  bool IsPreO2Stage = false;   // true when running at PipelineStartEP (pre_o2)
  unsigned OrigInsts = 0;
};

std::string parseRegion(const PassSpec &Spec) {
  std::string R = Spec.getLowerStr("region", "all");
  if (R == "non_loop" || R == "loops_only" || R == "entry_only")
    return R;
  return "all";
}

bool blockInRegion(const BasicBlock &BB, const Function &F, StringRef Region,
                   const LoopInfo *LI) {
  if (Region == "all")
    return true;
  if (Region == "entry_only")
    return &BB == &F.getEntryBlock();
  if (Region == "loops_only")
    return LI != nullptr && LI->getLoopDepth(&BB) > 0;
  if (Region == "non_loop")
    return LI == nullptr || LI->getLoopDepth(&BB) == 0;
  return true;
}

double effectiveLoopProb(double BaseProb, const BasicBlock &BB, StringRef Region,
                         const LoopInfo *LI, const PassRunContext &RunCtx) {
  if (RunCtx.MultiPassHeavy && Region == "all" && LI != nullptr && LI->getLoopDepth(&BB) > 0)
    return BaseProb * (RunCtx.IsPreO2Stage ? 0.15 : 0.25);
  return BaseProb;
}

// ---------------------------------------------------------------------------
// Read-only module key table (.obf.keys), function-local stack sink, & safety
// ---------------------------------------------------------------------------

constexpr unsigned kKeyTableSize = 64;

// Read-only key table (NEVER written at runtime -> 100% TSan-clean).
// isConstant=false keeps it in .data (blocking ISel constant folding without
// inflating .rodata), and hashing only the module basename guarantees
// deterministic key tables across ephemeral temp build directories.
GlobalVariable *getOrCreateKeyTable(Module &M, uint64_t Seed) {
  if (auto *G = M.getNamedGlobal(".obf.keys"))
    return G;
  LLVMContext &Ctx = M.getContext();
  StringRef ModName = llvm::sys::path::filename(M.getModuleIdentifier());
  Rng R(fnv1a(ModName, Seed ^ 0xA5A5A5A5DEADBEEFULL));
  SmallVector<Constant *, kKeyTableSize> Vals;
  Type *I64 = Type::getInt64Ty(Ctx);
  for (unsigned I = 0; I < kKeyTableSize; ++I)
    Vals.push_back(ConstantInt::get(I64, R.next() | 1ULL));
  auto *ArrTy = ArrayType::get(I64, kKeyTableSize);
  auto *GV = new GlobalVariable(
      M, ArrTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
      ConstantArray::get(ArrTy, Vals), ".obf.keys");
  GV->setAlignment(Align(8));
  return GV;
}

// Hoists all static AllocaInsts in Entry to the top of Entry, returning the
// iterator immediately after the last static AllocaInst.
BasicBlock::iterator hoistEntryAllocas(Function &F) {
  BasicBlock &Entry = F.getEntryBlock();
  SmallVector<AllocaInst *, 16> StaticAllocas;
  for (Instruction &I : Entry) {
    if (auto *AI = dyn_cast<AllocaInst>(&I)) {
      if (AI->isStaticAlloca())
        StaticAllocas.push_back(AI);
    }
  }
  Instruction *Anchor = &*Entry.begin();
  for (AllocaInst *AI : StaticAllocas) {
    if (AI != Anchor)
      AI->moveBefore(Anchor);
    else
      Anchor = Anchor->getNextNode();
  }
  BasicBlock::iterator It = Entry.begin();
  while (It != Entry.end() && isa<AllocaInst>(&*It))
    ++It;
  return It;
}

// Lazily creates a function-local static Entry-block stack sink (replaces the
// legacy global `.obf.sink` — zero mutable globals, 100% TSan & CFF safe).
AllocaInst *getOrCreateLocalSink(Function &F) {
  BasicBlock &Entry = F.getEntryBlock();
  for (Instruction &I : Entry) {
    if (auto *AI = dyn_cast<AllocaInst>(&I)) {
      if (AI->isStaticAlloca() && AI->getName() == "obf.sink" &&
          AI->getAllocatedType()->isIntegerTy(64))
        return AI;
    }
  }
  return new AllocaInst(Type::getInt64Ty(F.getContext()), 0, nullptr, Align(8),
                        "obf.sink", &*Entry.begin());
}

uint64_t getKeyConstant(GlobalVariable *Table, unsigned Idx) {
  Constant *Elem = Table->getInitializer()->getAggregateElement(Idx % kKeyTableSize);
  return cast<ConstantInt>(Elem)->getZExtValue();
}

// Loads a volatile 64-bit key entry, truncated to Ty, returning both the IR
// Value and its exact compile-time known APInt value.
std::pair<Value *, APInt> loadOpaqueKey(IRBuilder<> &B, GlobalVariable *Table,
                                        unsigned Idx, IntegerType *Ty) {
  unsigned Slot = Idx % kKeyTableSize;
  Type *I64 = B.getInt64Ty();
  Value *Gep = B.CreateInBoundsGEP(Table->getValueType(), Table,
                                   {B.getInt64(0), B.getInt64(Slot)});
  LoadInst *Ld = B.CreateLoad(I64, Gep);
  Ld->setAlignment(Align(8));
  Ld->setVolatile(true);
  Value *Val = Ld;
  uint64_t RawK = getKeyConstant(Table, Slot);
  unsigned W = Ty->getBitWidth();
  if (W < 64)
    Val = B.CreateTrunc(Val, Ty);
  APInt Known = W < 64 ? APInt(64, RawK).trunc(W) : APInt(64, RawK);
  return {Val, Known};
}

// Emits an opaque runtime zero of type Ty: (volatile_load(key[i]) ^ known_key[i]).
Value *emitOpaqueZero(IRBuilder<> &B, GlobalVariable *Table, Rng &R, IntegerType *Ty) {
  auto [KVal, Known] = loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), Ty);
  return B.CreateXor(KVal, ConstantInt::get(Ty, Known));
}

bool isSupportedIntTy(Type *Ty, unsigned MinWidth = 2) {
  auto *IT = dyn_cast<IntegerType>(Ty);
  return IT && IT->getBitWidth() >= MinWidth && IT->getBitWidth() <= 64;
}

// Emits ONE function-level argument-invariant opaque zero in Entry (strictly
// after all static allocas): `((freeze(arg) ^ K) * ((freeze(arg) ^ K) + 1)) & 1 == 0`.
// Skips dead arguments (DAE may pass `poison`), prefers `noundef`, and freezes
// the chosen argument (0 x86-64 overhead) to eliminate poison/undef UB.
// Returns nullptr cleanly on pointer-only / void-arg / dead-int-arg functions.
Value *emitEntryArgOpaqueZero(Function &F, GlobalVariable *Table, Rng &R) {
  Argument *Arg = nullptr;
  Argument *FallbackLiveArg = nullptr;
  for (Argument &A : F.args()) {
    if (A.use_empty() || !isSupportedIntTy(A.getType(), 2))
      continue;
    if (A.hasAttribute(Attribute::NoUndef)) {
      Arg = &A;
      break;
    }
    if (!FallbackLiveArg)
      FallbackLiveArg = &A;
  }
  if (!Arg)
    Arg = FallbackLiveArg;
  if (!Arg)
    return nullptr;

  BasicBlock::iterator InsIt = hoistEntryAllocas(F);
  Instruction *InsPt = &*InsIt;
  IRBuilder<> EB(InsPt);
  ObfGenTagger Tag(InsPt);

  auto *ArgTy = cast<IntegerType>(Arg->getType());
  auto [KV, _Known] =
      loadOpaqueKey(EB, Table, static_cast<unsigned>(R.below(kKeyTableSize)), ArgTy);
  Value *SafeArg = EB.CreateFreeze(Arg, "obf.arg.frz");
  Value *V = EB.CreateXor(SafeArg, KV);
  Value *Vp1 = EB.CreateAdd(V, ConstantInt::get(ArgTy, 1));
  Value *Prod = EB.CreateMul(V, Vp1);
  Value *Zero = EB.CreateAnd(Prod, ConstantInt::get(ArgTy, 1), "obf.argz");
  Tag.finish();
  return Zero;
}

bool isSanitizerOrRuntimeName(StringRef N) {
  return N.starts_with("asan.") || N.starts_with("__asan") ||
         N.starts_with("__ubsan") || N.starts_with("__sanitizer") ||
         N.starts_with("tsan.") || N.starts_with("__tsan") ||
         N.starts_with("msan.") || N.starts_with("__msan") ||
         N.starts_with("lsan.") || N.starts_with("__lsan") ||
         N.starts_with("hwasan.") || N.starts_with("__hwasan") ||
         N.starts_with("sancov.") || N.starts_with("__sancov") ||
         N.starts_with("__llvm_") || N.starts_with("llvm.") ||
         N.starts_with("_GLOBAL__sub_I_");
}

bool isEligibleFunction(Function &F) {
  if (F.isDeclaration() || F.empty())
    return false;
  if (F.isIntrinsic())
    return false;
  if (F.hasFnAttribute(Attribute::OptimizeNone) || F.hasFnAttribute(Attribute::Naked))
    return false;
  if (F.getSection().starts_with(".text.startup"))
    return false;
  if (isSanitizerOrRuntimeName(F.getName()))
    return false;
  return true;
}

std::string makeUniqueGlobalName(Module &M, const std::string &Prefix) {
  for (unsigned Suffix = 0;; ++Suffix) {
    std::string Cand = Prefix + "." + std::to_string(Suffix);
    if (!M.getNamedGlobal(Cand))
      return Cand;
  }
}

// ---------------------------------------------------------------------------
// Pass 1: mba_sub — Mixed Boolean-Arithmetic Substitution
//   params: prob=0.8, depth=1 (1..3), ops=add+sub+xor, opaque_zero=1,
//           max=2048 (1..4096), seed, region
// ---------------------------------------------------------------------------

struct MbaRewriter {
  IRBuilder<> &B;
  GlobalVariable *KeyTable;
  Rng &R;
  double SubProb;
  bool UseOpaqueZero;

  Value *mkBin(Instruction::BinaryOps Op, Value *X, Value *Y, unsigned Depth) {
    if (Depth > 0 && isSupportedIntTy(X->getType()) && R.chance(SubProb))
      return expand(Op, X, Y, Depth);
    return B.CreateBinOp(Op, X, Y);
  }

  Value *mkNot(Value *X) {
    return B.CreateXor(X, ConstantInt::getAllOnesValue(X->getType()));
  }

  Value *mkMul2(Value *X) {
    return B.CreateShl(X, ConstantInt::get(X->getType(), 1));
  }

  // Exact identities in Z / 2^w Z (wrapping two's-complement arithmetic, zero nsw/nuw).
  Value *expand(Instruction::BinaryOps Op, Value *X, Value *Y, unsigned Depth) {
    unsigned NextD = Depth - 1;
    auto And = [&](Value *A, Value *C) { return mkBin(Instruction::And, A, C, NextD); };
    auto Or = [&](Value *A, Value *C) { return mkBin(Instruction::Or, A, C, NextD); };
    auto Xor = [&](Value *A, Value *C) { return mkBin(Instruction::Xor, A, C, NextD); };
    auto Add = [&](Value *A, Value *C) { return mkBin(Instruction::Add, A, C, NextD); };
    auto Sub = [&](Value *A, Value *C) { return mkBin(Instruction::Sub, A, C, NextD); };

    auto *IntTy = cast<IntegerType>(X->getType());
    Value *One = ConstantInt::get(IntTy, 1);

    Value *Xs = X;
    if (UseOpaqueZero && Depth >= 1 && KeyTable != nullptr && R.chance(0.5)) {
      Value *Z = emitOpaqueZero(B, KeyTable, R, IntTy);
      Xs = B.CreateXor(X, Z);
    }

    switch (Op) {
    case Instruction::Add:
      switch (R.below(5)) {
      case 0: return Add(Xor(Xs, Y), mkMul2(And(Xs, Y)));         // (x^y) + 2*(x&y)
      case 1: return Add(Or(Xs, Y), And(Xs, Y));                  // (x|y) + (x&y)
      case 2: return Sub(mkMul2(Or(Xs, Y)), Xor(Xs, Y));          // 2*(x|y) - (x^y)
      case 3: return Sub(Sub(Xs, mkNot(Y)), One);                 // x - ~y - 1
      default: return mkNot(Sub(mkNot(Xs), Y));                   // ~(~x - y)
      }
    case Instruction::Sub:
      switch (R.below(5)) {
      case 0: return Sub(Xor(Xs, Y), mkMul2(And(mkNot(Xs), Y)));  // (x^y) - 2*(~x&y)
      case 1: return Sub(And(Xs, mkNot(Y)), And(mkNot(Xs), Y));   // (x&~y) - (~x&y)
      case 2: return Add(Add(Xs, mkNot(Y)), One);                 // x + ~y + 1
      case 3: return Add(Add(Xor(Xs, mkNot(Y)), mkMul2(And(Xs, mkNot(Y)))), One);
      default: return mkNot(Add(mkNot(Xs), Y));                   // ~(~x + y)
      }
    case Instruction::Xor:
      switch (R.below(5)) {
      case 0: return Sub(Or(Xs, Y), And(Xs, Y));                  // (x|y) - (x&y)
      case 1: return Or(And(Xs, mkNot(Y)), And(mkNot(Xs), Y));    // (x&~y) | (~x&y)
      case 2: return Sub(Add(Xs, Y), mkMul2(And(Xs, Y)));         // (x+y) - 2*(x&y)
      case 3: return And(Or(Xs, Y), mkNot(And(Xs, Y)));           // (x|y) & ~(x&y)
      default: return Add(And(mkNot(Xs), Y), And(Xs, mkNot(Y)));  // (~x&y) + (x&~y)
      }
    case Instruction::And:
      switch (R.below(4)) {
      case 0: return Sub(Or(Xs, Y), Xor(Xs, Y));                  // (x|y) - (x^y)
      case 1: return Sub(Add(Xs, Y), Or(Xs, Y));                  // (x+y) - (x|y)
      case 2: return mkNot(Or(mkNot(Xs), mkNot(Y)));              // ~(~x | ~y)
      default: return And(Xs, mkNot(Xor(Xs, Y)));                 // x & ~(x^y)
      }
    case Instruction::Or:
      switch (R.below(4)) {
      case 0: return Add(Xor(Xs, Y), And(Xs, Y));                 // (x^y) + (x&y)
      case 1: return Sub(Add(Xs, Y), And(Xs, Y));                 // (x+y) - (x&y)
      case 2: return mkNot(And(mkNot(Xs), mkNot(Y)));             // ~(~x & ~y)
      default: return Add(Xs, And(Y, mkNot(Xs)));                 // x + (y & ~x)
      }
    default:
      return B.CreateBinOp(Op, X, Y);
    }
  }
};

unsigned runMbaSub(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.8), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("mba_sub", Seed)));
  unsigned Depth = Spec.getU32Clamped("depth", 1, 1, 3);
  unsigned MaxOps = Spec.getU32Clamped("max", 2048, 1, 4096);
  if (RunCtx.MultiPassHeavy)
    MaxOps = std::min<unsigned>(MaxOps, std::max<unsigned>(2U, RunCtx.OrigInsts / 20U));
  bool UseOpaqueZero = Spec.getBool("opaque_zero", true);
  std::string Region = parseRegion(Spec);

  std::string OpsRaw = Spec.getLowerStr("ops", "add+sub+xor");
  for (char &Ch : OpsRaw) {
    if (Ch == '|' || Ch == ',')
      Ch = '+';
  }
  std::string Ops = "+" + OpsRaw + "+";

  bool DoAdd = Ops.find("+add+") != std::string::npos;
  bool DoSub = Ops.find("+sub+") != std::string::npos;
  bool DoXor = Ops.find("+xor+") != std::string::npos;
  bool DoAnd = Ops.find("+and+") != std::string::npos;
  bool DoOr = Ops.find("+or+") != std::string::npos;

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only" ||
      (RunCtx.MultiPassHeavy && Region == "all")) {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  SmallVector<BinaryOperator *, 64> Work;
  for (BasicBlock &BB : F) {
    if (!blockInRegion(BB, F, Region, LI.get()))
      continue;
    for (Instruction &I : BB) {
      auto *BO = dyn_cast<BinaryOperator>(&I);
      if (!BO || isObfGenerated(BO) || !isSupportedIntTy(BO->getType()))
        continue;
      switch (BO->getOpcode()) {
      case Instruction::Add:
        if (DoAdd)
          Work.push_back(BO);
        break;
      case Instruction::Sub:
        if (DoSub)
          Work.push_back(BO);
        break;
      case Instruction::Xor:
        if (DoXor && !match(BO->getOperand(1), m_AllOnes()) &&
            !match(BO->getOperand(0), m_AllOnes()))
          Work.push_back(BO);
        break;
      case Instruction::And:
        if (DoAnd)
          Work.push_back(BO);
        break;
      case Instruction::Or:
        if (DoOr)
          Work.push_back(BO);
        break;
      default:
        break;
      }
    }
  }

  GlobalVariable *KeyTable = nullptr;
  unsigned Count = 0;
  for (BinaryOperator *BO : Work) {
    double EffP = effectiveLoopProb(Prob, *BO->getParent(), Region, LI.get(), RunCtx);
    if (Count >= MaxOps || !R.chance(EffP))
      continue;
    if (!KeyTable && UseOpaqueZero)
      KeyTable = getOrCreateKeyTable(M, Seed);
    IRBuilder<> B(BO);
    ObfGenTagger Tag(BO);
    MbaRewriter Rewriter{B, KeyTable, R, std::max(Prob, 0.5), UseOpaqueZero};
    Value *NewVal = Rewriter.expand(BO->getOpcode(), BO->getOperand(0), BO->getOperand(1), Depth);
    Tag.finish();
    if (NewVal == BO)
      continue;
    BO->replaceAllUsesWith(NewVal);
    BO->eraseFromParent();
    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Pass 2: const_enc v2 — Integer Constant Obfuscation (classic | affine + arg_mix)
//   params: prob=0.9, steps=2 (1..6), min_abs=1, mode=affine, arg_mix=0,
//           max=2048 (1..4096), seed, region
// ---------------------------------------------------------------------------

bool canEncodeOperand(Instruction *I, unsigned OpNo) {
  if (isObfGenerated(I))
    return false;
  if (isa<PHINode>(I) || isa<SwitchInst>(I) || isa<GetElementPtrInst>(I) ||
      isa<AllocaInst>(I) || isa<InvokeInst>(I) || isa<CallBrInst>(I) ||
      isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I) ||
      isa<ExtractElementInst>(I) || isa<InsertElementInst>(I) ||
      isa<ShuffleVectorInst>(I) || isa<ExtractValueInst>(I) ||
      isa<InsertValueInst>(I) || isa<LandingPadInst>(I) || isa<FenceInst>(I))
    return false;
  if (auto *CI = dyn_cast<CallInst>(I)) {
    if (isa<IntrinsicInst>(CI) || CI->isInlineAsm() || CI->isMustTailCall())
      return false;
    if (Function *Callee = CI->getCalledFunction()) {
      if (isSanitizerOrRuntimeName(Callee->getName()))
        return false;
    }
    if (OpNo < CI->arg_size() && CI->paramHasAttr(OpNo, Attribute::ImmArg))
      return false;
  }
  if (auto *SI = dyn_cast<StoreInst>(I)) {
    if (SI->isAtomic())
      return false;
  }
  if (auto *LI = dyn_cast<LoadInst>(I)) {
    if (LI->isAtomic())
      return false;
  }
  return true;
}

Value *buildEncodedConstant(IRBuilder<> &B, GlobalVariable *Table, Rng &R,
                            const APInt &Target, unsigned Steps, bool AffineMode,
                            Value *ArgZero) {
  unsigned W = Target.getBitWidth();
  auto *Ty = cast<IntegerType>(B.getIntNTy(W));
  auto [Val, Cur] = loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), Ty);

  for (unsigned Step = 1; Step <= Steps; ++Step) {
    bool IsLast = (Step == Steps);

    if (IsLast) {
      if (AffineMode) {
        APInt OddM(W, R.next() | 1ULL, false);
        Val = B.CreateMul(Val, ConstantInt::get(Ty, OddM));
        Cur = Cur * OddM;
      }
      unsigned Op = static_cast<unsigned>(R.below(3)); // 0=add, 1=sub, 2=xor
      APInt RhsVal(W, 0);
      if (Op == 0)
        RhsVal = Target - Cur;
      else if (Op == 1)
        RhsVal = Cur - Target;
      else
        RhsVal = Target ^ Cur;
      Value *Rhs = ConstantInt::get(Ty, RhsVal);
      if (Op == 0) {
        Val = B.CreateAdd(Val, Rhs);
        Cur = Cur + RhsVal;
      } else if (Op == 1) {
        Val = B.CreateSub(Val, Rhs);
        Cur = Cur - RhsVal;
      } else {
        Val = B.CreateXor(Val, Rhs);
        Cur = Cur ^ RhsVal;
      }
    } else {
      unsigned Op = static_cast<unsigned>(R.below(AffineMode ? 4 : 3));
      Value *Rhs = nullptr;
      APInt RhsVal(W, 0);
      if (R.below(2)) {
        auto [KVal, KKnown] =
            loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), Ty);
        Rhs = KVal;
        RhsVal = KKnown;
      } else {
        RhsVal = APInt(W, R.next() | 1ULL, false);
        Rhs = ConstantInt::get(Ty, RhsVal);
      }

      if (Op == 0) {
        Val = B.CreateAdd(Val, Rhs);
        Cur = Cur + RhsVal;
      } else if (Op == 1) {
        Val = B.CreateSub(Val, Rhs);
        Cur = Cur - RhsVal;
      } else if (Op == 2) {
        Val = B.CreateXor(Val, Rhs);
        Cur = Cur ^ RhsVal;
      } else {
        Val = B.CreateMul(Val, Rhs);
        Cur = Cur * RhsVal;
      }
    }
  }

  if (ArgZero) {
    Value *AZ = (ArgZero->getType() == Ty) ? ArgZero : B.CreateZExtOrTrunc(ArgZero, Ty);
    Val = B.CreateXor(Val, AZ);
  }

  assert(Cur == Target && "const_enc chain must reconstruct exact constant");
  return Val;
}

unsigned runConstEnc(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.9), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("const_enc", Seed)));
  unsigned Steps = Spec.getU32Clamped("steps", 2, 1, 6);
  unsigned MaxSites = Spec.getU32Clamped("max", 2048, 1, 4096);
  if (RunCtx.MultiPassHeavy)
    MaxSites = std::min<unsigned>(MaxSites, std::max<unsigned>(2U, RunCtx.OrigInsts / 18U));
  uint64_t MinAbs = Spec.getU64("min_abs", 1);
  std::string Mode = Spec.getLowerStr("mode", "affine");
  bool AffineMode = (Mode != "classic");
  bool ArgMix = Spec.getBool("arg_mix", false);
  std::string Region = parseRegion(Spec);

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only" ||
      (RunCtx.MultiPassHeavy && Region == "all")) {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  struct Site {
    Instruction *Inst;
    unsigned OpNo;
  };
  SmallVector<Site, 64> Selected;
  for (BasicBlock &BB : F) {
    if (!blockInRegion(BB, F, Region, LI.get()))
      continue;
    double EffP = effectiveLoopProb(Prob, BB, Region, LI.get(), RunCtx);
    for (Instruction &I : BB) {
      if (isObfGenerated(&I))
        continue;
      for (unsigned Op = 0; Op < I.getNumOperands(); ++Op) {
        if (Selected.size() >= MaxSites)
          break;
        auto *C = dyn_cast<ConstantInt>(I.getOperand(Op));
        if (!C)
          continue;
        unsigned W = C->getBitWidth();
        if (W != 8 && W != 16 && W != 32 && W != 64)
          continue;
        APInt V = C->getValue();
        APInt Neg = -V;
        uint64_t Mag = std::min(V.getZExtValue(), Neg.getZExtValue());
        if (Mag < MinAbs)
          continue;
        if (!canEncodeOperand(&I, Op))
          continue;
        if (!R.chance(EffP))
          continue;
        Selected.push_back({&I, Op});
      }
      if (Selected.size() >= MaxSites)
        break;
    }
    if (Selected.size() >= MaxSites)
      break;
  }

  if (Selected.empty())
    return 0;

  GlobalVariable *Table = getOrCreateKeyTable(M, Seed);
  Value *ArgZero = ArgMix ? emitEntryArgOpaqueZero(F, Table, R) : nullptr;

  unsigned Count = 0;
  for (const Site &St : Selected) {
    auto *C = dyn_cast<ConstantInt>(St.Inst->getOperand(St.OpNo));
    if (!C)
      continue;
    IRBuilder<> B(St.Inst);
    ObfGenTagger Tag(St.Inst);
    Value *Enc = buildEncodedConstant(B, Table, R, C->getValue(), Steps, AffineMode, ArgZero);
    Tag.finish();
    St.Inst->setOperand(St.OpNo, Enc);
    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Shared Opaque Predicates (bcf & bb_split)
// ---------------------------------------------------------------------------

// Always evaluates to true (i1 1) for every possible value of X.
// When FastOnly=true, avoids urem division (protects loop runtime SLA).
Value *buildOpaqueTrue(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Value *X,
                       bool FastOnly = false) {
  LLVMContext &Ctx = B.getContext();
  Type *I64 = Type::getInt64Ty(Ctx);
  Type *I16 = Type::getInt16Ty(Ctx);
  auto *IntTy = cast<IntegerType>(X->getType());
  auto [KV, _Known] =
      loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
  Value *V = B.CreateXor(X, KV);

  static constexpr unsigned kFastCases[3] = {0, 1, 3};
  unsigned Choice = FastOnly ? kFastCases[R.below(3)] : static_cast<unsigned>(R.below(5));

  switch (Choice) {
  case 0: {
    // (v * (v + 1)) is always even in Z / 2^w Z
    Value *Next = B.CreateAdd(V, ConstantInt::get(IntTy, 1));
    Value *Prod = B.CreateMul(V, Next);
    return B.CreateICmpEQ(B.CreateAnd(Prod, ConstantInt::get(IntTy, 1)),
                          ConstantInt::get(IntTy, 0));
  }
  case 1: {
    // Squares mod 4 are always 0 or 1 (< 2)
    Value *Sq = B.CreateMul(V, V);
    return B.CreateICmpULT(B.CreateAnd(Sq, ConstantInt::get(IntTy, 3)),
                           ConstantInt::get(IntTy, 2));
  }
  case 2: {
    // Quadratic residues mod 7 are {0, 1, 2, 4}, never 3, 5, or 6.
    Value *T = B.CreateZExt(B.CreateZExtOrTrunc(V, I16), I64);
    Value *Sq = B.CreateMul(T, T);
    uint64_t NonRes = (R.below(3) == 0) ? 3 : ((R.below(2) == 0) ? 5 : 6);
    return B.CreateICmpNE(B.CreateURem(Sq, ConstantInt::get(I64, 7)),
                          ConstantInt::get(I64, NonRes));
  }
  case 3: {
    // (v & k) <=_u (v | k) for all bitvectors
    auto [K2, _K2Known] =
        loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
    return B.CreateICmpULE(B.CreateAnd(V, K2), B.CreateOr(V, K2));
  }
  default: {
    // (t^3 - t) == (t-1)*t*(t+1) is always divisible by 6 (t in 0..65535 -> no overflow)
    Value *T = B.CreateZExt(B.CreateZExtOrTrunc(V, I16), I64);
    Value *Cube = B.CreateMul(B.CreateMul(T, T), T);
    return B.CreateICmpEQ(B.CreateURem(B.CreateSub(Cube, T), ConstantInt::get(I64, 6)),
                          ConstantInt::get(I64, 0));
  }
  }
}

Value *pickDominatingInt(Function &F, BasicBlock &HeadBB, IRBuilder<> &B,
                         GlobalVariable *Table, Rng &R) {
  SmallVector<Value *, 8> Cands;
  SmallVector<Value *, 8> NoUndefArgs;
  SmallVector<Value *, 8> OtherLiveArgs;
  for (Argument &Arg : F.args()) {
    if (Arg.use_empty() || !isSupportedIntTy(Arg.getType()))
      continue;
    if (Arg.hasAttribute(Attribute::NoUndef))
      NoUndefArgs.push_back(&Arg);
    else
      OtherLiveArgs.push_back(&Arg);
  }
  if (!NoUndefArgs.empty())
    Cands.append(NoUndefArgs.begin(), NoUndefArgs.end());
  else
    Cands.append(OtherLiveArgs.begin(), OtherLiveArgs.end());

  for (PHINode &Phi : HeadBB.phis()) {
    if (!Phi.use_empty() && isSupportedIntTy(Phi.getType()))
      Cands.push_back(&Phi);
  }
  if (Cands.empty() || R.below(100) < 40) {
    return loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), B.getInt64Ty())
        .first;
  }
  Value *Picked = Cands[static_cast<size_t>(R.below(Cands.size()))];
  return B.CreateFreeze(Picked, "obf.dom.frz");
}

// ---------------------------------------------------------------------------
// Pass 3: bcf — Bogus Control Flow (Thread-Safe Local Stack Sink)
//   params: prob=0.4, junk=6 (1..24), loop=1, min_insts=1, seed, region
// ---------------------------------------------------------------------------

unsigned runBcf(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.4), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("bcf", Seed)));
  unsigned JunkLen = Spec.getU32Clamped("junk", 6, 1, 24);
  if (RunCtx.MultiPassHeavy && RunCtx.OrigInsts < 90U)
    JunkLen = std::min(JunkLen, 2U);
  bool BackEdge = Spec.getBool("loop", true);
  uint64_t MinInsts = Spec.getU64("min_insts", 1);
  std::string Region = parseRegion(Spec);

  DominatorTree DT(F);
  LoopInfo LI(DT);

  SmallVector<std::pair<BasicBlock *, bool>, 32> OrigBlocks; // (BB, InLoop)
  for (BasicBlock &BB : F) {
    if (BB.isEHPad() || BB.hasAddressTaken())
      continue;
    if (!blockInRegion(BB, F, Region, &LI))
      continue;
    OrigBlocks.push_back({&BB, LI.getLoopDepth(&BB) > 0});
  }

  if (OrigBlocks.empty())
    return 0;

  unsigned MaxBcfSites =
      RunCtx.MultiPassHeavy
          ? std::max<unsigned>(1U, RunCtx.OrigInsts / 40U)
          : static_cast<unsigned>(OrigBlocks.size());
  SmallVector<std::pair<BasicBlock *, bool>, 16> Selected;
  for (const auto &EntryPair : OrigBlocks) {
    if (Selected.size() >= MaxBcfSites)
      break;
    BasicBlock *BB = EntryPair.first;
    bool InLoop = EntryPair.second;
    if (static_cast<uint64_t>(BB->size()) <= MinInsts)
      continue;
    bool ForceOne = (Selected.empty() && OrigBlocks.size() <= 2 && Prob > 0.0);
    double EffP = effectiveLoopProb(Prob, *BB, Region, &LI, RunCtx);
    if (!ForceOne && !R.chance(EffP))
      continue;
    Selected.push_back({BB, InLoop});
  }

  if (Selected.empty())
    return 0;

  GlobalVariable *Table = nullptr;
  AllocaInst *LocalSink = nullptr;
  bool HoistedEntry = false;
  unsigned Count = 0;

  for (const auto &Sel : Selected) {
    BasicBlock *BB = Sel.first;
    bool InLoop = Sel.second;

    if (BB == &F.getEntryBlock() && !HoistedEntry) {
      hoistEntryAllocas(F);
      HoistedEntry = true;
    }

    Instruction *SplitPt = BB->getFirstNonPHIOrDbgOrLifetime();
    if (!SplitPt)
      continue;
    BasicBlock::iterator It = SplitPt->getIterator();
    while (It != BB->end() && isa<AllocaInst>(&*It))
      ++It;
    if (It == BB->end())
      continue;

    if (!Table)
      Table = getOrCreateKeyTable(M, Seed);
    if (!LocalSink)
      LocalSink = getOrCreateLocalSink(F);

    BasicBlock *Body = BB->splitBasicBlock(It, BB->getName() + ".bcf.body");
    Instruction *OldBr = BB->getTerminator();

    BasicBlock *Bogus = BasicBlock::Create(Ctx, BB->getName() + ".bcf.bogus", &F, Body);

    // Build opaque branch in head block BB (fast bit/mul predicate in loops).
    {
      IRBuilder<> HeadB(OldBr);
      ObfGenTagger Tag(OldBr);
      Value *X = pickDominatingInt(F, *BB, HeadB, Table, R);
      Value *Pred = buildOpaqueTrue(HeadB, Table, R, X, /*FastOnly=*/InLoop);
      bool Invert = (R.below(2) != 0);
      if (Invert)
        Pred = HeadB.CreateNot(Pred);
      BranchInst::Create(Invert ? Bogus : Body, Invert ? Body : Bogus, Pred, OldBr);
      Tag.finish();
      OldBr->eraseFromParent();
    }

    // Populate dead bogus block with non-elidable arithmetic & local stack sink store.
    {
      IRBuilder<> BogusB(Bogus);
      ObfGenTagger Tag(Bogus);
      Value *Acc = pickDominatingInt(F, *BB, BogusB, Table, R);
      auto *AccTy = cast<IntegerType>(Acc->getType());
      unsigned W = AccTy->getBitWidth();
      for (unsigned I = 0; I < JunkLen; ++I) {
        Value *K = (R.below(2) != 0)
                       ? loadOpaqueKey(BogusB, Table,
                                       static_cast<unsigned>(R.below(kKeyTableSize)), AccTy)
                             .first
                       : ConstantInt::get(AccTy, R.next() | 1ULL);
        switch (R.below(5)) {
        case 0: Acc = BogusB.CreateAdd(Acc, K); break;
        case 1: Acc = BogusB.CreateXor(Acc, K); break;
        case 2: Acc = BogusB.CreateMul(Acc, K); break;
        case 3: Acc = BogusB.CreateSub(K, Acc); break;
        default: {
          Value *Sh1 = BogusB.CreateShl(Acc, ConstantInt::get(AccTy, 1));
          Value *Sh2 = BogusB.CreateLShr(Acc, ConstantInt::get(AccTy, W - 1));
          Acc = BogusB.CreateOr(Sh1, Sh2);
          break;
        }
        }
      }
      Value *SinkVal = BogusB.CreateZExtOrTrunc(Acc, BogusB.getInt64Ty());
      StoreInst *St = BogusB.CreateStore(SinkVal, LocalSink);
      St->setAlignment(Align(8));
      St->setVolatile(true);

      if (BackEdge) {
        Value *Y = pickDominatingInt(F, *BB, BogusB, Table, R);
        Value *P2 = buildOpaqueTrue(BogusB, Table, R, Y, /*FastOnly=*/true);
        BogusB.CreateCondBr(P2, Body, Bogus);
      } else {
        BogusB.CreateBr(Body);
      }
      Tag.finish();
    }

    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Pass 4: cff v2 — Control-Flow Flattening (MBA-Coupled State + O(1) Dispatch)
//   params: prob=1.0, min_blocks=2, max_blocks=512 (2..1024),
//           split_straight=1, mba_state=1, seed, region
// ---------------------------------------------------------------------------

bool isCffEligible(Function &F, unsigned MaxBlocks) {
  if (!isEligibleFunction(F))
    return false;
  if (F.size() > MaxBlocks)
    return false;
  if (F.callsFunctionThatReturnsTwice())
    return false;
  BasicBlock &Entry = F.getEntryBlock();
  if (pred_begin(&Entry) != pred_end(&Entry))
    return false;
  for (BasicBlock &BB : F) {
    if (BB.isEHPad() || BB.hasAddressTaken())
      return false;
    Instruction *Term = BB.getTerminator();
    if (!Term || (!isa<BranchInst>(Term) && !isa<SwitchInst>(Term) &&
                  !isa<ReturnInst>(Term) && !isa<UnreachableInst>(Term)))
      return false;
    for (Instruction &I : BB) {
      if (I.getType()->isTokenTy())
        return false;
      if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        if (&BB != &Entry || !AI->isStaticAlloca())
          return false;
      }
      if (auto *CI = dyn_cast<CallInst>(&I)) {
        if (CI->isMustTailCall())
          return false;
      }
    }
  }
  return true;
}

size_t countCffSplittableInsts(const BasicBlock &BB) {
  size_t NonAlloca = 0;
  for (const Instruction &I : BB) {
    if (!isa<PHINode>(&I) && !isa<AllocaInst>(&I) && !I.isTerminator() &&
        !isa<DbgInfoIntrinsic>(&I))
      ++NonAlloca;
  }
  return NonAlloca;
}

// Read-only capacity check: predicts how many blocks splitStraightLineForCff can produce.
unsigned estimateSplittableBlockCount(const Function &F, unsigned TargetBlocks) {
  SmallVector<size_t, 16> Counts;
  for (const BasicBlock &BB : F)
    Counts.push_back(countCffSplittableInsts(BB));
  while (Counts.size() < TargetBlocks) {
    auto BestIt = std::max_element(Counts.begin(), Counts.end());
    if (BestIt == Counts.end() || *BestIt < 4)
      break;
    size_t C = *BestIt;
    size_t Half = C / 2;
    *BestIt = Half;
    Counts.push_back(C - Half);
  }
  return static_cast<unsigned>(Counts.size());
}

void splitStraightLineForCff(Function &F, unsigned TargetBlocks) {
  hoistEntryAllocas(F);
  while (F.size() < TargetBlocks) {
    BasicBlock *Best = nullptr;
    size_t BestCount = 0;
    for (BasicBlock &BB : F) {
      size_t NonAlloca = countCffSplittableInsts(BB);
      if (NonAlloca > BestCount) {
        BestCount = NonAlloca;
        Best = &BB;
      }
    }
    if (!Best || BestCount < 4)
      break;
    size_t Half = BestCount / 2;
    size_t Seen = 0;
    Instruction *SplitAt = nullptr;
    for (Instruction &I : *Best) {
      if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() ||
          isa<DbgInfoIntrinsic>(&I))
        continue;
      if (Seen == Half) {
        SplitAt = &I;
        break;
      }
      ++Seen;
    }
    if (!SplitAt)
      break;
    Best->splitBasicBlock(SplitAt, Best->getName() + ".cff.seg");
  }
}

unsigned runCff(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("cff", Seed)));
  double Prob = std::clamp(Spec.getDouble("prob", 1.0), 0.0, 1.0);
  if (Prob <= 0.0 || !R.chance(Prob))
    return 0;

  unsigned MaxBlocks = Spec.getU32Clamped("max_blocks", 512, 2, 1024);
  uint64_t RawMinBlocks = Spec.getU64("min_blocks", 2);
  if (RawMinBlocks > MaxBlocks)
    return 0;
  unsigned MinBlocks = static_cast<unsigned>(std::max<uint64_t>(RawMinBlocks, 2ULL));
  unsigned EffMin = MinBlocks;
  bool SplitStraight = Spec.getBool("split_straight", true);
  bool MbaState = Spec.getBool("mba_state", true);
  std::string Region = parseRegion(Spec);

  if (!isCffEligible(F, MaxBlocks))
    return 0;

  // Pre-mutation feasibility & region checks (P0-2 Fix #4: ZERO mutations before commit).
  SmallPtrSet<BasicBlock *, 32> RegionSet;
  if (Region == "all") {
    unsigned TargetBlocks = std::min(std::max(EffMin, 3U), MaxBlocks);
    if (F.size() < EffMin) {
      if (!SplitStraight)
        return 0;
      if (estimateSplittableBlockCount(F, TargetBlocks) < EffMin)
        return 0;
    }
    if (SplitStraight && F.size() < TargetBlocks)
      splitStraightLineForCff(F, TargetBlocks);
    if (F.size() < EffMin)
      return 0;
    for (BasicBlock &BB : F)
      RegionSet.insert(&BB);
  } else {
    DominatorTree DT(F);
    LoopInfo LI(DT);
    for (BasicBlock &BB : F) {
      if (blockInRegion(BB, F, Region, &LI))
        RegionSet.insert(&BB);
    }
    if (Region == "entry_only" && SplitStraight && RegionSet.size() < EffMin) {
      // Bound Entry splitting strictly by available headroom (MaxBlocks - F.size())
      // BEFORE running simulation, hoistEntryAllocas, or any IR mutation.
      unsigned Room = (MaxBlocks > F.size())
                          ? (MaxBlocks - static_cast<unsigned>(F.size()))
                          : 0U;
      unsigned MaxEntrySegs = 1U + Room;
      if (MaxEntrySegs < EffMin)
        return 0;
      unsigned Need = std::min(std::max(EffMin, 3U), MaxEntrySegs);

      BasicBlock &Entry = F.getEntryBlock();
      size_t EntryInsts = countCffSplittableInsts(Entry);
      if (EntryInsts < 4)
        return 0;
      SmallVector<size_t, 8> Sim{EntryInsts};
      while (Sim.size() < Need) {
        auto BestIt = std::max_element(Sim.begin(), Sim.end());
        if (BestIt == Sim.end() || *BestIt < 4)
          break;
        size_t C = *BestIt;
        *BestIt = C / 2;
        Sim.push_back(C - C / 2);
      }
      if (Sim.size() < EffMin)
        return 0;

      // Commit point: guaranteed >= EffMin segments without exceeding MaxBlocks.
      hoistEntryAllocas(F);
      SmallVector<BasicBlock *, 8> EntrySegs{&Entry};
      while (EntrySegs.size() < Need && F.size() < MaxBlocks) {
        BasicBlock *Best = nullptr;
        size_t BestCount = 0;
        for (BasicBlock *Seg : EntrySegs) {
          size_t C = countCffSplittableInsts(*Seg);
          if (C > BestCount) {
            BestCount = C;
            Best = Seg;
          }
        }
        if (!Best || BestCount < 4)
          break;
        size_t Half = BestCount / 2;
        size_t Seen = 0;
        Instruction *SplitAt = nullptr;
        for (Instruction &I : *Best) {
          if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() ||
              isa<DbgInfoIntrinsic>(&I))
            continue;
          if (Seen == Half) {
            SplitAt = &I;
            break;
          }
          ++Seen;
        }
        if (!SplitAt)
          break;
        BasicBlock *NewSeg = Best->splitBasicBlock(SplitAt, Best->getName() + ".cff.seg");
        EntrySegs.push_back(NewSeg);
        RegionSet.insert(NewSeg);
      }
    }
    if (RegionSet.size() < EffMin)
      return 0;
  }

  LLVMContext &Ctx = F.getContext();
  Module &M = *F.getParent();
  GlobalVariable *KeyTable = getOrCreateKeyTable(M, Seed);

  // Drop lifetime intrinsics safely: for Region == "all" drop all; for scoped
  // regions drop ONLY intrinsics inside RegionSet or paired with pointers whose
  // lifetime markers appear in RegionSet (preserving untouched non-region blocks).
  SmallVector<Instruction *, 16> Lifetimes;
  if (Region == "all") {
    for (Instruction &I : instructions(F)) {
      if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
        if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
            II->getIntrinsicID() == Intrinsic::lifetime_end)
          Lifetimes.push_back(II);
      }
    }
  } else {
    SmallPtrSet<const Value *, 16> FlattenedLifetimePtrs;
    for (BasicBlock *BB : RegionSet) {
      for (Instruction &I : *BB) {
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
              II->getIntrinsicID() == Intrinsic::lifetime_end) {
            if (II->arg_size() >= 2)
              FlattenedLifetimePtrs.insert(II->getArgOperand(1)->stripPointerCasts());
          }
        }
      }
    }
    for (BasicBlock &BB : F) {
      bool InReg = RegionSet.count(&BB) != 0;
      for (Instruction &I : BB) {
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
              II->getIntrinsicID() == Intrinsic::lifetime_end) {
            const Value *Ptr =
                (II->arg_size() >= 2) ? II->getArgOperand(1)->stripPointerCasts() : nullptr;
            if (InReg || (Ptr && FlattenedLifetimePtrs.count(Ptr)))
              Lifetimes.push_back(II);
          }
        }
      }
    }
  }
  for (Instruction *I : Lifetimes)
    I->eraseFromParent();

  BasicBlock &Entry = F.getEntryBlock();
  BasicBlock::iterator AfterAllocas = hoistEntryAllocas(F);

  bool EntryFlattened = RegionSet.count(&Entry) != 0;
  BasicBlock *FirstBB = nullptr;
  if (EntryFlattened) {
    FirstBB = Entry.splitBasicBlock(AfterAllocas, "cff.first");
    RegionSet.erase(&Entry);
    RegionSet.insert(FirstBB);
  }

  SmallVector<BasicBlock *, 32> Flattened;
  SmallPtrSet<BasicBlock *, 32> FlattenedSet;
  for (BasicBlock &BB : F) {
    if (&BB != &Entry && RegionSet.count(&BB)) {
      Flattened.push_back(&BB);
      FlattenedSet.insert(&BB);
    }
  }
  assert(Flattened.size() >= 2 && "CFF pre-mutation guard must guarantee >= 2 blocks");

  SmallVector<BasicBlock *, 32> DispatchTargets;
  SmallPtrSet<BasicBlock *, 32> InDispatch;
  DenseMap<BasicBlock *, BasicBlock *> InTrampMap;
  std::map<std::pair<BasicBlock *, BasicBlock *>, BasicBlock *> ExtTrampMap;

  if (Region == "all") {
    // Full-function CFF: all non-Entry blocks are flattened, so demote all PHIs
    // and cross-block registers to static Entry stack slots.
    Instruction *AllocaPt = Entry.getTerminator();
    SmallVector<PHINode *, 32> Phis;
    for (BasicBlock &BB : F) {
      for (PHINode &P : BB.phis())
        Phis.push_back(&P);
    }
    for (PHINode *P : Phis)
      DemotePHIToStack(P, AllocaPt);

    SmallVector<Instruction *, 64> Escapes;
    for (BasicBlock &BB : F) {
      if (&BB == &Entry)
        continue;
      for (Instruction &I : BB) {
        if (!I.getType()->isVoidTy() && I.isUsedOutsideOfBlock(&BB))
          Escapes.push_back(&I);
      }
    }
    for (Instruction *I : Escapes)
      DemoteRegToStack(*I, /*VolatileLoads=*/false, AllocaPt);

    for (BasicBlock *BB : Flattened) {
      if (InDispatch.insert(BB).second)
        DispatchTargets.push_back(BB);
    }
    for (BasicBlock *BB : Flattened) {
      Instruction *Term = BB->getTerminator();
      for (BasicBlock *Succ : successors(Term)) {
        if (Succ != &Entry && InDispatch.insert(Succ).second)
          DispatchTargets.push_back(Succ);
      }
    }
  } else {
    // Scoped region CFF: NEVER demote PHIs in non-Flattened blocks, NEVER insert
    // reg2mem stores into non-Flattened predecessors, and ONLY spill instructions
    // whose uses lose dominance under post-rewrite DominatorTree!
    SmallPtrSet<BasicBlock *, 32> HasFlatPred;
    if (EntryFlattened && FirstBB)
      HasFlatPred.insert(FirstBB);
    for (BasicBlock *Src : Flattened) {
      for (BasicBlock *Succ : successors(Src->getTerminator())) {
        if (FlattenedSet.count(Succ))
          HasFlatPred.insert(Succ);
      }
    }

    SmallPtrSet<BasicBlock *, 32> HasExtPred;
    for (BasicBlock *BB : Flattened) {
      for (BasicBlock *Pred : predecessors(BB)) {
        if (!FlattenedSet.count(Pred) && !(EntryFlattened && Pred == &Entry)) {
          HasExtPred.insert(BB);
          break;
        }
      }
    }

    // 1a. Flattened blocks with flattened predecessors and ZERO external predecessors:
    //     DemotePHIToStack touches ONLY Flattened blocks (0 mutations outside region).
    SmallVector<PHINode *, 32> PureFlatPhis;
    for (BasicBlock *BB : Flattened) {
      if (HasFlatPred.count(BB) && !HasExtPred.count(BB)) {
        for (PHINode &P : BB->phis())
          PureFlatPhis.push_back(&P);
      }
    }
    for (PHINode *P : PureFlatPhis)
      DemotePHIToStack(P, &*Entry.begin());

    // 1b. Flattened blocks with BOTH flattened and external predecessors + PHIs:
    //     Route flattened incoming values through a tiny `.cff.in` trampoline
    //     so external predecessors keep 100% untouched PHIs and zero spills.
    for (BasicBlock *BB : Flattened) {
      if (!HasFlatPred.count(BB) || !HasExtPred.count(BB) || BB->phis().empty())
        continue;
      BasicBlock *InTramp = BasicBlock::Create(Ctx, BB->getName() + ".cff.in", &F, BB);
      BranchInst *InBr = BranchInst::Create(BB, InTramp);
      markObfGen(InBr);
      InTrampMap[BB] = InTramp;

      for (PHINode &P : BB->phis()) {
        SmallVector<std::pair<BasicBlock *, Value *>, 8> FlatIncoming;
        SmallPtrSet<BasicBlock *, 8> SeenFlatPreds;
        for (unsigned Idx = P.getNumIncomingValues(); Idx-- > 0;) {
          BasicBlock *Pred = P.getIncomingBlock(Idx);
          if (FlattenedSet.count(Pred)) {
            if (SeenFlatPreds.insert(Pred).second)
              FlatIncoming.push_back({Pred, P.getIncomingValue(Idx)});
            P.removeIncomingValue(Idx, /*DeletePHIIfEmpty=*/false);
          }
        }
        if (!FlatIncoming.empty()) {
          auto *Slot =
              new AllocaInst(P.getType(), 0, nullptr, P.getName() + ".cff.phi", &*Entry.begin());
          for (const auto &Pair : FlatIncoming) {
            StoreInst *St = new StoreInst(Pair.second, Slot, Pair.first->getTerminator());
            markObfGen(St);
          }
          LoadInst *Ld =
              new LoadInst(P.getType(), Slot, P.getName() + ".cff.in.ld", InTramp->getTerminator());
          markObfGen(Ld);
          P.addIncoming(Ld, InTramp);
        } else {
          P.addIncoming(UndefValue::get(P.getType()), InTramp);
        }
      }
    }

    // 2. External targets (Src in Flattened, Dst not in Flattened) that have PHIs:
    //    Emit a 1-instruction `.cff.ext` trampoline per (Src, Dst) pair, collapse any
    //    duplicate incoming edges from Src, and redirect Dst's PHI incoming block to
    //    ExtTramp so Dst stays 100% free of reg2mem spills!
    for (BasicBlock *Src : Flattened) {
      Instruction *Term = Src->getTerminator();
      DenseMap<BasicBlock *, unsigned> SuccCounts;
      SmallVector<BasicBlock *, 8> UniqueSuccs;
      for (BasicBlock *Succ : successors(Term)) {
        if (++SuccCounts[Succ] == 1)
          UniqueSuccs.push_back(Succ);
      }
      for (BasicBlock *Dst : UniqueSuccs) {
        if (Dst == &Entry || FlattenedSet.count(Dst))
          continue;
        if (Dst->phis().empty())
          continue;
        unsigned Multiplicity = SuccCounts[Dst];
        if (Multiplicity > 1) {
          for (PHINode &Phi : Dst->phis()) {
            for (unsigned Rem = 1; Rem < Multiplicity; ++Rem)
              Phi.removeIncomingValue(Src, /*DeletePHIIfEmpty=*/false);
          }
        }
        BasicBlock *ExtTramp = BasicBlock::Create(Ctx, Dst->getName() + ".cff.ext", &F, Dst);
        BranchInst *ExtBr = BranchInst::Create(Dst, ExtTramp);
        markObfGen(ExtBr);
        Dst->replacePhiUsesWith(Src, ExtTramp);
        ExtTrampMap[{Src, Dst}] = ExtTramp;
      }
    }

    // 3. Populate DispatchTargets ONLY with actual dispatch targets.
    auto ResolveScoped = [&](BasicBlock *Src, BasicBlock *OrigSucc) -> BasicBlock * {
      if (FlattenedSet.count(OrigSucc)) {
        auto It = InTrampMap.find(OrigSucc);
        return (It != InTrampMap.end()) ? It->second : OrigSucc;
      }
      auto It = ExtTrampMap.find({Src, OrigSucc});
      return (It != ExtTrampMap.end()) ? It->second : OrigSucc;
    };

    if (EntryFlattened && FirstBB) {
      auto It = InTrampMap.find(FirstBB);
      BasicBlock *T0 = (It != InTrampMap.end()) ? It->second : FirstBB;
      if (InDispatch.insert(T0).second)
        DispatchTargets.push_back(T0);
    }
    for (BasicBlock *Src : Flattened) {
      for (BasicBlock *Succ : successors(Src->getTerminator())) {
        if (Succ == &Entry)
          continue;
        BasicBlock *T = ResolveScoped(Src, Succ);
        if (InDispatch.insert(T).second)
          DispatchTargets.push_back(T);
      }
    }
    if (DispatchTargets.empty()) {
      for (BasicBlock *BB : Flattened) {
        if (InDispatch.insert(BB).second)
          DispatchTargets.push_back(BB);
      }
    }
  }

  auto ResolveTarget = [&](BasicBlock *Src, BasicBlock *OrigSucc) -> BasicBlock * {
    if (Region == "all")
      return OrigSucc;
    if (FlattenedSet.count(OrigSucc)) {
      auto It = InTrampMap.find(OrigSucc);
      return (It != InTrampMap.end()) ? It->second : OrigSucc;
    }
    auto It = ExtTrampMap.find({Src, OrigSucc});
    return (It != ExtTrampMap.end()) ? It->second : OrigSucc;
  };

  // Allocate state variable cleanly at top of Entry (static Entry alloca).
  auto *I32 = Type::getInt32Ty(Ctx);
  auto *StateVar = new AllocaInst(I32, 0, nullptr, Align(4), "cff.state", &*Entry.begin());

  // Optionally emit ONE argument-invariant opaque zero in Entry (dominates all blocks).
  Value *ArgOZ32 = nullptr;
  if (MbaState) {
    Value *RawArgOZ = emitEntryArgOpaqueZero(F, KeyTable, R);
    if (RawArgOZ) {
      if (RawArgOZ->getType() == I32) {
        ArgOZ32 = RawArgOZ;
      } else {
        Instruction *AfterArg = cast<Instruction>(RawArgOZ)->getNextNode();
        IRBuilder<> AB(AfterArg);
        ObfGenTagger Tag(AfterArg);
        ArgOZ32 = AB.CreateZExtOrTrunc(RawArgOZ, I32, "cff.argz");
        Tag.finish();
      }
    }
  }

  BasicBlock *Dispatch = BasicBlock::Create(Ctx, "cff.dispatch", &F);

  // Fisher-Yates shuffle DispatchTargets so physical order does not match IDs.
  R.shuffle(DispatchTargets);

  unsigned MaskKeyIdx = static_cast<unsigned>(R.below(kKeyTableSize));
  uint32_t MaskConst = static_cast<uint32_t>(getKeyConstant(KeyTable, MaskKeyIdx));
  unsigned AddKeyIdx = static_cast<unsigned>(R.below(kKeyTableSize));
  if (AddKeyIdx == MaskKeyIdx)
    AddKeyIdx = (AddKeyIdx + 1) % kKeyTableSize;
  uint32_t AddConst = static_cast<uint32_t>(getKeyConstant(KeyTable, AddKeyIdx));
  uint32_t AffA = static_cast<uint32_t>((R.next() | 1ULL) & 0xFFFFFFFFULL);
  uint32_t InvA = static_cast<uint32_t>(modInv2W(AffA, 32));

  std::map<BasicBlock *, uint32_t> StateIds;
  if (MbaState) {
    // Contiguous shuffled logical IDs [Base .. Base + N - 1] (no uint32 wrap):
    // stored values are fully scattered via ((Id * AffA + AddConst) ^ MaskConst),
    // while the decoded switch is contiguous for O(1) ind_br table dispatch!
    uint32_t Base = static_cast<uint32_t>(R.next() & 0x7FFFFFFFU);
    for (size_t I = 0; I < DispatchTargets.size(); ++I)
      StateIds[DispatchTargets[I]] = Base + static_cast<uint32_t>(I);
  } else {
    std::set<uint32_t> UsedIds;
    for (BasicBlock *BB : DispatchTargets) {
      uint32_t Id = 0;
      do {
        Id = static_cast<uint32_t>(R.next());
      } while (!UsedIds.insert(Id).second);
      StateIds[BB] = Id;
    }
  }

  auto EncodedIdConst = [&](BasicBlock *Target) -> ConstantInt * {
    uint32_t Id = StateIds[Target];
    uint32_t Enc = MbaState ? (((Id * AffA) + AddConst) ^ MaskConst) : (Id ^ MaskConst);
    return ConstantInt::get(I32, Enc);
  };

  auto EmitEncodedTransition = [&](IRBuilder<> &B, Value *EncVal) -> Value * {
    if (MbaState && ArgOZ32)
      return B.CreateXor(EncVal, ArgOZ32);
    return EncVal;
  };

  // Entry initializes state variable (and jumps to Dispatch when Entry was flattened).
  {
    Instruction *OldEntryBr = Entry.getTerminator();
    IRBuilder<> EB(OldEntryBr);
    ObfGenTagger Tag(OldEntryBr);
    BasicBlock *InitTarget = nullptr;
    if (EntryFlattened) {
      auto It = InTrampMap.find(FirstBB);
      InitTarget = (It != InTrampMap.end()) ? It->second : FirstBB;
    } else {
      InitTarget = DispatchTargets.front();
    }
    Value *InitVal = EmitEncodedTransition(EB, EncodedIdConst(InitTarget));
    StoreInst *InitStore = EB.CreateStore(InitVal, StateVar);
    InitStore->setAlignment(Align(4));
    InitStore->setVolatile(true);
    if (EntryFlattened) {
      EB.CreateBr(Dispatch);
      Tag.finish();
      OldEntryBr->eraseFromParent();
    } else {
      Tag.finish();
    }
  }

  // Dispatcher decodes state and switches onto target blocks.
  {
    IRBuilder<> DB(Dispatch);
    ObfGenTagger Tag(Dispatch);
    LoadInst *CurRaw = DB.CreateLoad(I32, StateVar, "cff.raw");
    CurRaw->setAlignment(Align(4));
    CurRaw->setVolatile(true);
    Value *MaskVal = loadOpaqueKey(DB, KeyTable, MaskKeyIdx, I32).first;
    Value *CurState = nullptr;
    if (MbaState) {
      Value *AddVal = loadOpaqueKey(DB, KeyTable, AddKeyIdx, I32).first;
      Value *Unmasked = DB.CreateXor(CurRaw, MaskVal);
      if (ArgOZ32) {
        Unmasked = DB.CreateXor(Unmasked, ArgOZ32);
      } else {
        Value *KeyOZ = emitOpaqueZero(DB, KeyTable, R, I32);
        Unmasked = DB.CreateXor(Unmasked, KeyOZ);
      }
      Value *Subbed = DB.CreateSub(Unmasked, AddVal);
      CurState = DB.CreateMul(Subbed, ConstantInt::get(I32, InvA), "cff.cur");
    } else {
      CurState = DB.CreateXor(CurRaw, MaskVal, "cff.cur");
    }
    // Using Dispatch itself as the unreachable default edge marks Dispatch as a
    // self-successor, preventing LLVM's x86-64 TailDuplicator from duplicating
    // the entire indirect-jump dispatcher into every flattened block (0 runtime cost).
    SwitchInst *Sw = DB.CreateSwitch(CurState, Dispatch,
                                     static_cast<unsigned>(DispatchTargets.size()));
    for (BasicBlock *BB : DispatchTargets)
      Sw->addCase(ConstantInt::get(I32, StateIds[BB]), BB);
    Tag.finish();
  }

  // Rewrite terminators of flattened blocks to update state and jump to Dispatch.
  for (BasicBlock *BB : Flattened) {
    Instruction *Term = BB->getTerminator();
    if (auto *Br = dyn_cast<BranchInst>(Term)) {
      IRBuilder<> TB(Br);
      ObfGenTagger Tag(Br);
      if (Br->isUnconditional()) {
        BasicBlock *Succ = ResolveTarget(BB, Br->getSuccessor(0));
        Value *Next = EmitEncodedTransition(TB, EncodedIdConst(Succ));
        StoreInst *St = TB.CreateStore(Next, StateVar);
        St->setAlignment(Align(4));
        St->setVolatile(true);
        TB.CreateBr(Dispatch);
      } else {
        BasicBlock *TrueBB = ResolveTarget(BB, Br->getSuccessor(0));
        BasicBlock *FalseBB = ResolveTarget(BB, Br->getSuccessor(1));
        Value *Sel =
            TB.CreateSelect(Br->getCondition(), EncodedIdConst(TrueBB), EncodedIdConst(FalseBB));
        Value *Next = EmitEncodedTransition(TB, Sel);
        StoreInst *St = TB.CreateStore(Next, StateVar);
        St->setAlignment(Align(4));
        St->setVolatile(true);
        TB.CreateBr(Dispatch);
      }
      Tag.finish();
      Br->eraseFromParent();
    } else if (auto *Sw = dyn_cast<SwitchInst>(Term)) {
      std::map<BasicBlock *, BasicBlock *> Trampolines;
      auto GetTramp = [&](BasicBlock *OrigTarget) -> BasicBlock * {
        BasicBlock *Target = ResolveTarget(BB, OrigTarget);
        auto It = Trampolines.find(Target);
        if (It != Trampolines.end())
          return It->second;
        BasicBlock *Tr = BasicBlock::Create(Ctx, BB->getName() + ".cff.sw", &F, Dispatch);
        IRBuilder<> TrB(Tr);
        ObfGenTagger Tag(Tr);
        Value *Next = EmitEncodedTransition(TrB, EncodedIdConst(Target));
        StoreInst *St = TrB.CreateStore(Next, StateVar);
        St->setAlignment(Align(4));
        St->setVolatile(true);
        TrB.CreateBr(Dispatch);
        Tag.finish();
        Trampolines[Target] = Tr;
        return Tr;
      };
      Sw->setDefaultDest(GetTramp(Sw->getDefaultDest()));
      for (auto &Case : Sw->cases())
        Case.setSuccessor(GetTramp(Case.getCaseSuccessor()));
    }
  }

  // Post-rewrite DominatorTree scoped demotion for Region != "all":
  // ONLY spill non-Entry instructions (including PHIs) that actually have a use
  // not dominated under PostDT, and rewrite ONLY those non-dominated uses!
  // All dominated uses inside untouched hot loops/non-region blocks stay in SSA.
  if (Region != "all") {
    DominatorTree PostDT(F);
    SmallVector<Instruction *, 32> NonDomDefs;
    for (BasicBlock &BB : F) {
      if (&BB == &Entry)
        continue;
      for (Instruction &I : BB) {
        if (I.getType()->isVoidTy() || isa<AllocaInst>(&I))
          continue;
        bool NeedsSpill = false;
        for (Use &U : I.uses()) {
          if (!PostDT.dominates(&I, U)) {
            NeedsSpill = true;
            break;
          }
        }
        if (NeedsSpill)
          NonDomDefs.push_back(&I);
      }
    }

    for (Instruction *I : NonDomDefs) {
      SmallVector<Use *, 8> BadUses;
      for (Use &U : I->uses()) {
        if (!PostDT.dominates(I, U))
          BadUses.push_back(&U);
      }
      if (BadUses.empty())
        continue;

      auto *Slot =
          new AllocaInst(I->getType(), 0, nullptr, I->getName() + ".cff.spill", &*Entry.begin());
      Instruction *StorePt =
          isa<PHINode>(I) ? &*I->getParent()->getFirstInsertionPt() : I->getNextNode();
      StoreInst *St = new StoreInst(I, Slot, StorePt);
      markObfGen(St);

      DenseMap<BasicBlock *, LoadInst *> PhiBlockLoads;
      DenseMap<Instruction *, LoadInst *> InstLoads;
      for (Use *U : BadUses) {
        if (auto *PN = dyn_cast<PHINode>(U->getUser())) {
          BasicBlock *IncBB = PN->getIncomingBlock(*U);
          LoadInst *&Ld = PhiBlockLoads[IncBB];
          if (!Ld) {
            Ld = new LoadInst(I->getType(), Slot, I->getName() + ".cff.ld",
                              IncBB->getTerminator());
            markObfGen(Ld);
          }
          U->set(Ld);
        } else {
          Instruction *UserI = cast<Instruction>(U->getUser());
          LoadInst *&Ld = InstLoads[UserI];
          if (!Ld) {
            Ld = new LoadInst(I->getType(), Slot, I->getName() + ".cff.ld", UserI);
            markObfGen(Ld);
          }
          U->set(Ld);
        }
      }
    }
  }

  return static_cast<unsigned>(Flattened.size());
}

// ---------------------------------------------------------------------------
// Pass 5: ind_br — Key-Encrypted PC-Relative Indirect Branching (0 RELA/TEXTREL)
//   params: prob=0.6, targets=all (all|cond|switch), key_per_edge=0,
//           max_sites=128 (1..512), seed, region
// ---------------------------------------------------------------------------

BasicBlock *getOrCreateIndBrAnchor(Function &F) {
  BasicBlock &Entry = F.getEntryBlock();
  BasicBlock::iterator AfterAllocas = hoistEntryAllocas(F);

  // Reuse Entry's single fallthrough target when Entry holds ONLY static allocas + br.
  if (auto *Br = dyn_cast<BranchInst>(&*AfterAllocas)) {
    if (Br->isUnconditional()) {
      BasicBlock *Succ = Br->getSuccessor(0);
      if (Succ != &Entry && !Succ->isEHPad())
        return Succ;
    }
  }
  return Entry.splitBasicBlock(AfterAllocas, "obf.anchor");
}

void collapseDuplicatePhiEntries(BasicBlock *PredBB,
                                 const SmallVectorImpl<BasicBlock *> &UniqueTargets,
                                 const DenseMap<BasicBlock *, unsigned> &OldCounts) {
  for (BasicBlock *UT : UniqueTargets) {
    auto It = OldCounts.find(UT);
    if (It == OldCounts.end() || It->second <= 1)
      continue;
    unsigned OldC = It->second;
    for (PHINode &Phi : UT->phis()) {
      for (unsigned Rem = 1; Rem < OldC; ++Rem)
        Phi.removeIncomingValue(PredBB, /*DeletePHIIfEmpty=*/false);
    }
  }
}

void emitIndBrFromIndex(Function &F, Instruction *OldTerm, BasicBlock *Anchor,
                        GlobalVariable *KeyTable, Rng &R, bool KeyPerEdge,
                        const SmallVectorImpl<BasicBlock *> &UniqueTargets,
                        const SmallVectorImpl<BasicBlock *> &TableEntries, Value *Idx64) {
  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  Type *I8 = Type::getInt8Ty(Ctx);
  Type *I32 = Type::getInt32Ty(Ctx);
  Type *I64 = Type::getInt64Ty(Ctx);

  BasicBlock *PredBB = OldTerm->getParent();
  DenseMap<BasicBlock *, unsigned> OldCounts;
  for (BasicBlock *Succ : successors(OldTerm))
    ++OldCounts[Succ];

  unsigned SharedKIdx = static_cast<unsigned>(R.below(kKeyTableSize));
  Constant *AnchorPtoI =
      ConstantExpr::getPtrToInt(BlockAddress::get(&F, Anchor), I64);

  SmallVector<Constant *, 32> RTabElems;
  SmallVector<Constant *, 32> KIdxElems;
  RTabElems.reserve(TableEntries.size());
  if (KeyPerEdge)
    KIdxElems.reserve(TableEntries.size());

  // Additive i32 PC-relative table:
  //   entry[j] = trunc((ptrtoint(BA(Dest_j)) - ptrtoint(BA(Anchor))) + Key64_j to i32)
  // Verified zero RELA/TEXTREL/INIT_ARRAY on BOTH GNU ld and ld.lld!
  for (BasicBlock *T : TableEntries) {
    unsigned KIdx = KeyPerEdge ? static_cast<unsigned>(R.below(kKeyTableSize)) : SharedKIdx;
    uint64_t KConst = getKeyConstant(KeyTable, KIdx);
    Constant *DestPtoI = ConstantExpr::getPtrToInt(BlockAddress::get(&F, T), I64);
    Constant *Diff = ConstantExpr::getSub(DestPtoI, AnchorPtoI);
    Constant *Enc64 = ConstantExpr::getAdd(Diff, ConstantInt::get(I64, KConst));
    Constant *Enc32 = ConstantExpr::getTrunc(Enc64, I32);
    RTabElems.push_back(Enc32);
    if (KeyPerEdge)
      KIdxElems.push_back(ConstantInt::get(I8, static_cast<uint8_t>(KIdx)));
  }

  auto *RTabTy = ArrayType::get(I32, RTabElems.size());
  std::string RTabName = makeUniqueGlobalName(M, ".obf.rtab." + F.getName().str());
  auto *RTabGV = new GlobalVariable(
      M, RTabTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
      ConstantArray::get(RTabTy, RTabElems), RTabName);
  RTabGV->setAlignment(Align(4));

  GlobalVariable *KIdxGV = nullptr;
  ArrayType *KIdxTy = nullptr;
  if (KeyPerEdge) {
    KIdxTy = ArrayType::get(I8, KIdxElems.size());
    std::string KIdxName = makeUniqueGlobalName(M, ".obf.kidx." + F.getName().str());
    KIdxGV = new GlobalVariable(
        M, KIdxTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
        ConstantArray::get(KIdxTy, KIdxElems), KIdxName);
    KIdxGV->setAlignment(Align(1));
  }

  IRBuilder<> B(OldTerm);
  ObfGenTagger Tag(OldTerm);

  Value *EncPtr = B.CreateInBoundsGEP(RTabTy, RTabGV, {B.getInt64(0), Idx64});
  LoadInst *Enc32 = B.CreateLoad(I32, EncPtr);
  Enc32->setAlignment(Align(4));

  Value *Key32 = nullptr;
  if (KeyPerEdge) {
    Value *KIPtr = B.CreateInBoundsGEP(KIdxTy, KIdxGV, {B.getInt64(0), Idx64});
    LoadInst *KI8 = B.CreateLoad(I8, KIPtr);
    KI8->setAlignment(Align(1));
    Value *KI64 = B.CreateZExt(KI8, I64);
    Value *KPtr = B.CreateInBoundsGEP(KeyTable->getValueType(), KeyTable,
                                       {B.getInt64(0), KI64});
    LoadInst *KLd = B.CreateLoad(I64, KPtr);
    KLd->setAlignment(Align(8));
    KLd->setVolatile(true);
    Key32 = B.CreateTrunc(KLd, I32);
  } else {
    Key32 = loadOpaqueKey(B, KeyTable, SharedKIdx, cast<IntegerType>(I32)).first;
  }

  Value *Off32 = B.CreateSub(Enc32, Key32);
  Value *Off64 = B.CreateSExt(Off32, I64);
  Value *Addr64 = B.CreateAdd(AnchorPtoI, Off64);
  Value *TgtPtr = B.CreateIntToPtr(Addr64, PointerType::getUnqual(Ctx));

  IndirectBrInst *IBr = B.CreateIndirectBr(TgtPtr, static_cast<unsigned>(UniqueTargets.size()));
  for (BasicBlock *UT : UniqueTargets)
    IBr->addDestination(UT);
  Tag.finish();

  collapseDuplicatePhiEntries(PredBB, UniqueTargets, OldCounts);
  OldTerm->eraseFromParent();
}

unsigned runIndBr(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.6), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("ind_br", Seed)));
  std::string Targets = Spec.getLowerStr("targets", "all");
  bool KeyPerEdge = Spec.getBool("key_per_edge", false);
  unsigned MaxSites = Spec.getU32Clamped("max_sites", 128, 1, 512);
  std::string Region = parseRegion(Spec);

  bool DoCond = (Targets == "all" || Targets == "cond");
  bool DoUncond = (Targets == "all");
  bool DoSwitch = (Targets == "all" || Targets == "switch");

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only") {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  BasicBlock &Entry = F.getEntryBlock();

  auto HasUnsafeSucc = [&](Instruction *Term) -> bool {
    for (BasicBlock *S : successors(Term)) {
      if (S == &Entry || S->isEHPad())
        return true;
    }
    return false;
  };

  auto IsPureEntryFallthrough = [&](BasicBlock &BB, BranchInst *Br) -> bool {
    if (&BB != &Entry || !Br->isUnconditional())
      return false;
    for (Instruction &I : BB) {
      if (&I == Br)
        continue;
      if (!isa<AllocaInst>(&I) && !isa<DbgInfoIntrinsic>(&I))
        return false;
    }
    return true;
  };

  SmallVector<SwitchInst *, 16> SwitchCands;
  SmallVector<BranchInst *, 32> CondCands;
  SmallVector<BranchInst *, 32> UncondCands;

  for (BasicBlock &BB : F) {
    if (BB.isEHPad() || !blockInRegion(BB, F, Region, LI.get()))
      continue;
    Instruction *Term = BB.getTerminator();
    if (!Term || HasUnsafeSucc(Term))
      continue;
    if (auto *Sw = dyn_cast<SwitchInst>(Term)) {
      if (DoSwitch && Sw->getNumCases() >= 1 &&
          isSupportedIntTy(Sw->getCondition()->getType(), 1))
        SwitchCands.push_back(Sw);
    } else if (auto *Br = dyn_cast<BranchInst>(Term)) {
      if (Br->isConditional()) {
        if (DoCond)
          CondCands.push_back(Br);
      } else {
        if (DoUncond && !IsPureEntryFallthrough(BB, Br))
          UncondCands.push_back(Br);
      }
    }
  }

  // Prioritize SwitchInst sites (especially cff.dispatch) for reliable CFG blinding.
  SmallVector<SwitchInst *, 16> SelectedSwitches;
  for (SwitchInst *Sw : SwitchCands) {
    if (SelectedSwitches.size() >= MaxSites)
      break;
    bool ForceFirst = (SelectedSwitches.empty() && Prob >= 0.5);
    if (ForceFirst || R.chance(Prob))
      SelectedSwitches.push_back(Sw);
  }

  unsigned BudgetLeft = MaxSites - static_cast<unsigned>(SelectedSwitches.size());
  unsigned CondCap =
      (!SelectedSwitches.empty() && RunCtx.MultiPassHeavy) ? 0U : BudgetLeft;
  SmallVector<BranchInst *, 32> SelectedConds;
  for (BranchInst *Br : CondCands) {
    if (SelectedConds.size() >= CondCap)
      break;
    if (R.chance(Prob))
      SelectedConds.push_back(Br);
  }

  BudgetLeft -= static_cast<unsigned>(SelectedConds.size());
  // When a switch (e.g., cff.dispatch) is already blinded in a heavy multi-pass
  // pipeline, skip redundant `br label %cff.dispatch` rewrites to protect .text/runtime SLAs.
  unsigned UncondCap =
      SelectedSwitches.empty()
          ? BudgetLeft
          : (RunCtx.MultiPassHeavy ? 0U : std::min(BudgetLeft, 4U));
  SmallVector<BranchInst *, 32> SelectedUnconds;
  for (BranchInst *Br : UncondCands) {
    if (SelectedUnconds.size() >= UncondCap)
      break;
    if (R.chance(Prob))
      SelectedUnconds.push_back(Br);
  }

  if (SelectedSwitches.empty() && SelectedConds.empty() && SelectedUnconds.empty())
    return 0;

  GlobalVariable *KeyTable = getOrCreateKeyTable(M, Seed);
  BasicBlock *Anchor = getOrCreateIndBrAnchor(F);
  Type *I32 = Type::getInt32Ty(Ctx);
  Type *I64 = Type::getInt64Ty(Ctx);
  unsigned Count = 0;

  // 1. Rewrite selected SwitchInst terminators.
  for (SwitchInst *Sw : SelectedSwitches) {
    BasicBlock *Def = Sw->getDefaultDest();
    SmallVector<BasicBlock *, 32> UniqueTargets;
    DenseMap<BasicBlock *, unsigned> TargetToIdx;
    auto GetUniqueIdx = [&](BasicBlock *BB) -> unsigned {
      auto It = TargetToIdx.find(BB);
      if (It != TargetToIdx.end())
        return It->second;
      unsigned Idx = static_cast<unsigned>(UniqueTargets.size());
      TargetToIdx[BB] = Idx;
      UniqueTargets.push_back(BB);
      return Idx;
    };

    unsigned DefIdx = GetUniqueIdx(Def);
    std::vector<std::pair<uint64_t, unsigned>> Sorted;
    Sorted.reserve(Sw->getNumCases());
    for (auto &Case : Sw->cases()) {
      uint64_t Val = Case.getCaseValue()->getZExtValue();
      unsigned TIdx = GetUniqueIdx(Case.getCaseSuccessor());
      Sorted.push_back({Val, TIdx});
    }
    std::sort(Sorted.begin(), Sorted.end(),
              [](const auto &A, const auto &B) { return A.first < B.first; });

    uint64_t N = Sorted.size();
    uint64_t MinVal = Sorted.front().first;
    uint64_t MaxVal = Sorted.back().first;
    uint64_t SpanM1 = MaxVal - MinVal;
    bool Contiguous = (SpanM1 == N - 1) && (MinVal <= std::numeric_limits<uint64_t>::max() - SpanM1);
    bool SmallDense = (SpanM1 < 64) && ((SpanM1 + 1) <= 2 * N);

    if (Contiguous || SmallDense) {
      // Fast Path 1: O(1) bounds-checked direct table dispatch (hits every cff(mba_state=1)!).
      uint64_t Span = SpanM1 + 1;
      SmallVector<BasicBlock *, 32> TableEntries(static_cast<size_t>(Span + 1), Def);
      for (const auto &KV : Sorted)
        TableEntries[static_cast<size_t>(KV.first - MinVal)] = UniqueTargets[KV.second];

      IRBuilder<> B(Sw);
      ObfGenTagger Tag(Sw);
      Value *Cond = Sw->getCondition();
      Value *Cond64 = (Cond->getType() == I64) ? Cond : B.CreateZExt(Cond, I64);
      Value *Delta = (MinVal == 0) ? Cond64 : B.CreateSub(Cond64, B.getInt64(MinVal));
      Value *InRange = B.CreateICmpULT(Delta, B.getInt64(Span));
      Value *Idx64 = B.CreateSelect(InRange, Delta, B.getInt64(Span));
      Tag.finish();

      emitIndBrFromIndex(F, Sw, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, TableEntries,
                         Idx64);
    } else if (N <= 8) {
      // Fast Path 2: compact unrolled select chain for small sparse switches.
      IRBuilder<> B(Sw);
      ObfGenTagger Tag(Sw);
      Value *Cond = Sw->getCondition();
      Value *Cond64 = (Cond->getType() == I64) ? Cond : B.CreateZExt(Cond, I64);
      Value *Idx64 = B.getInt64(DefIdx);
      for (const auto &KV : Sorted) {
        Value *Eq = B.CreateICmpEQ(Cond64, B.getInt64(KV.first));
        Idx64 = B.CreateSelect(Eq, B.getInt64(KV.second), Idx64);
      }
      Tag.finish();

      emitIndBrFromIndex(F, Sw, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, UniqueTargets,
                         Idx64);
    } else {
      // General Path 3: overflow-free O(log N) binary search over sorted rodata arrays.
      BasicBlock *PredBB = Sw->getParent();
      Value *Cond64 = nullptr;
      {
        IRBuilder<> PreB(Sw);
        ObfGenTagger Tag(Sw);
        Value *Cond = Sw->getCondition();
        Cond64 = (Cond->getType() == I64) ? Cond : PreB.CreateZExt(Cond, I64);
        Tag.finish();
      }

      BasicBlock *DispBB = PredBB->splitBasicBlock(Sw, PredBB->getName() + ".indbr.disp");
      BasicBlock *SwLoop = BasicBlock::Create(Ctx, PredBB->getName() + ".indbr.loop", &F, DispBB);
      BasicBlock *SwBody = BasicBlock::Create(Ctx, PredBB->getName() + ".indbr.body", &F, DispBB);
      BasicBlock *SwStep = BasicBlock::Create(Ctx, PredBB->getName() + ".indbr.step", &F, DispBB);
      BasicBlock *SwFound = BasicBlock::Create(Ctx, PredBB->getName() + ".indbr.hit", &F, DispBB);
      BasicBlock *SwMiss = BasicBlock::Create(Ctx, PredBB->getName() + ".indbr.miss", &F, DispBB);

      // Redirect PredBB -> SwLoop.
      cast<BranchInst>(PredBB->getTerminator())->setSuccessor(0, SwLoop);

      SmallVector<Constant *, 32> ValElems;
      SmallVector<Constant *, 32> IdxElems;
      ValElems.reserve(static_cast<size_t>(N));
      IdxElems.reserve(static_cast<size_t>(N));
      for (const auto &KV : Sorted) {
        ValElems.push_back(ConstantInt::get(I64, KV.first));
        IdxElems.push_back(ConstantInt::get(I32, KV.second));
      }
      auto *ValsTy = ArrayType::get(I64, ValElems.size());
      auto *IdxsTy = ArrayType::get(I32, IdxElems.size());
      auto *ValsGV = new GlobalVariable(
          M, ValsTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
          ConstantArray::get(ValsTy, ValElems),
          makeUniqueGlobalName(M, ".obf.swvals." + F.getName().str()));
      ValsGV->setAlignment(Align(8));
      auto *IdxsGV = new GlobalVariable(
          M, IdxsTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
          ConstantArray::get(IdxsTy, IdxElems),
          makeUniqueGlobalName(M, ".obf.swidx." + F.getName().str()));
      IdxsGV->setAlignment(Align(4));

      // SwLoop: phi lo, hi; check lo < hi.
      PHINode *LoPhi = nullptr;
      PHINode *HiPhi = nullptr;
      {
        IRBuilder<> LB(SwLoop);
        ObfGenTagger Tag(SwLoop);
        LoPhi = LB.CreatePHI(I64, 2, "sw.lo");
        HiPhi = LB.CreatePHI(I64, 2, "sw.hi");
        LoPhi->addIncoming(LB.getInt64(0), PredBB);
        HiPhi->addIncoming(LB.getInt64(N), PredBB);
        Value *More = LB.CreateICmpULT(LoPhi, HiPhi);
        LB.CreateCondBr(More, SwBody, SwMiss);
        Tag.finish();
      }

      // SwBody: mid = lo + ((hi - lo) >> 1); load val; check eq.
      Value *MidVal = nullptr;
      Value *KeyVal = nullptr;
      {
        IRBuilder<> BBld(SwBody);
        ObfGenTagger Tag(SwBody);
        Value *Diff = BBld.CreateSub(HiPhi, LoPhi);
        Value *Half = BBld.CreateLShr(Diff, BBld.getInt64(1));
        MidVal = BBld.CreateAdd(LoPhi, Half, "sw.mid");
        Value *VPtr = BBld.CreateInBoundsGEP(ValsTy, ValsGV, {BBld.getInt64(0), MidVal});
        LoadInst *VLd = BBld.CreateLoad(I64, VPtr);
        VLd->setAlignment(Align(8));
        KeyVal = VLd;
        Value *Eq = BBld.CreateICmpEQ(KeyVal, Cond64);
        BBld.CreateCondBr(Eq, SwFound, SwStep);
        Tag.finish();
      }

      // SwStep: update lo/hi.
      {
        IRBuilder<> SB(SwStep);
        ObfGenTagger Tag(SwStep);
        Value *Lt = SB.CreateICmpULT(KeyVal, Cond64);
        Value *MidP1 = SB.CreateAdd(MidVal, SB.getInt64(1));
        Value *LoNext = SB.CreateSelect(Lt, MidP1, LoPhi);
        Value *HiNext = SB.CreateSelect(Lt, HiPhi, MidVal);
        LoPhi->addIncoming(LoNext, SwStep);
        HiPhi->addIncoming(HiNext, SwStep);
        SB.CreateBr(SwLoop);
        Tag.finish();
      }

      // SwFound: load target index.
      Value *FoundIdx = nullptr;
      {
        IRBuilder<> FB(SwFound);
        ObfGenTagger Tag(SwFound);
        Value *IPtr = FB.CreateInBoundsGEP(IdxsTy, IdxsGV, {FB.getInt64(0), MidVal});
        LoadInst *ILd = FB.CreateLoad(I32, IPtr);
        ILd->setAlignment(Align(4));
        FoundIdx = FB.CreateZExt(ILd, I64);
        FB.CreateBr(DispBB);
        Tag.finish();
      }

      // SwMiss: fall back to DefIdx.
      {
        IRBuilder<> MB(SwMiss);
        ObfGenTagger Tag(SwMiss);
        MB.CreateBr(DispBB);
        Tag.finish();
      }

      // DispBB: merge index and emit indirectbr replacing Sw.
      PHINode *IdxPhi = nullptr;
      {
        IRBuilder<> DB(Sw);
        ObfGenTagger Tag(Sw);
        IdxPhi = DB.CreatePHI(I64, 2, "sw.idx");
        IdxPhi->addIncoming(FoundIdx, SwFound);
        IdxPhi->addIncoming(DB.getInt64(DefIdx), SwMiss);
        Tag.finish();
      }

      emitIndBrFromIndex(F, Sw, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, UniqueTargets,
                         IdxPhi);
    }
    ++Count;
  }

  // 2. Rewrite selected conditional BranchInst terminators.
  for (BranchInst *Br : SelectedConds) {
    BasicBlock *T = Br->getSuccessor(0);
    BasicBlock *FBB = Br->getSuccessor(1);
    if (T == FBB) {
      // Degenerate conditional branch with identical targets: 2-entry table, 1 unique dest.
      SmallVector<BasicBlock *, 1> UniqueTargets{T};
      SmallVector<BasicBlock *, 2> TableEntries{T, T};
      IRBuilder<> B(Br);
      ObfGenTagger Tag(Br);
      Value *OZ = emitOpaqueZero(B, KeyTable, R, cast<IntegerType>(I64));
      Value *Idx64 = B.CreateAnd(OZ, B.getInt64(1));
      Tag.finish();
      emitIndBrFromIndex(F, Br, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, TableEntries,
                         Idx64);
    } else {
      bool Swap = (R.below(2) != 0);
      SmallVector<BasicBlock *, 2> UniqueTargets =
          Swap ? SmallVector<BasicBlock *, 2>{T, FBB} : SmallVector<BasicBlock *, 2>{FBB, T};
      IRBuilder<> B(Br);
      ObfGenTagger Tag(Br);
      Value *Idx64 =
          Swap ? B.CreateSelect(Br->getCondition(), B.getInt64(0), B.getInt64(1))
               : B.CreateZExt(Br->getCondition(), I64);
      Tag.finish();
      emitIndBrFromIndex(F, Br, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, UniqueTargets,
                         Idx64);
    }
    ++Count;
  }

  // 3. Rewrite selected unconditional BranchInst terminators (0 decoy CFG edges -> PHI-safe).
  for (BranchInst *Br : SelectedUnconds) {
    BasicBlock *T = Br->getSuccessor(0);
    SmallVector<BasicBlock *, 1> UniqueTargets{T};
    SmallVector<BasicBlock *, 2> TableEntries{T, T};
    IRBuilder<> B(Br);
    ObfGenTagger Tag(Br);
    Value *OZ = emitOpaqueZero(B, KeyTable, R, cast<IntegerType>(I64));
    Value *Idx64 = B.CreateAnd(OZ, B.getInt64(1));
    Tag.finish();
    emitIndBrFromIndex(F, Br, Anchor, KeyTable, R, KeyPerEdge, UniqueTargets, TableEntries, Idx64);
    ++Count;
  }

  return Count;
}

// ---------------------------------------------------------------------------
// Pass 6: bb_split — Basic Block Splitting + Opaque Guard + Fisher-Yates Shuffle
//   params: prob=0.6, max_splits=3 (1..6), min_insts=4 (2..32),
//           shuffle=1, opaque_guard=1, max_blocks=256 (16..512), seed, region
// ---------------------------------------------------------------------------

unsigned runBbSplit(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.6), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("bb_split", Seed)));
  unsigned MaxSplits = Spec.getU32Clamped("max_splits", 3, 1, 6);
  unsigned MinInsts = Spec.getU32Clamped("min_insts", 4, 2, 32);
  bool DoShuffle = Spec.getBool("shuffle", true);
  bool OpaqueGuard = Spec.getBool("opaque_guard", true);
  unsigned MaxBlocks = Spec.getU32Clamped("max_blocks", 256, 16, 512);
  std::string Region = parseRegion(Spec);

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only") {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  // Multi-pass soft caps (protects tiny CFGs before CFF and pre_o2 before inlining/unrolling).
  unsigned EffMaxSplits = MaxSplits;
  unsigned MaxAddedBlocks = MaxBlocks;
  if (RunCtx.MultiPassHeavy) {
    if (RunCtx.IsPreO2Stage || RunCtx.OrigInsts < 90U) {
      EffMaxSplits = std::min(MaxSplits, 1U);
      MaxAddedBlocks = 2U;
    } else if (F.size() >= 12) {
      EffMaxSplits = std::min(MaxSplits, 1U);
      MaxAddedBlocks = 4U;
    }
  }

  SmallVector<BasicBlock *, 32> OrigBlocks;
  SmallPtrSet<BasicBlock *, 32> RegionShuffleSet;
  BasicBlock &EntryBB = F.getEntryBlock();
  for (BasicBlock &BB : F) {
    if (BB.isEHPad() || BB.hasAddressTaken())
      continue;
    if (!blockInRegion(BB, F, Region, LI.get()))
      continue;
    OrigBlocks.push_back(&BB);
    if (&BB != &EntryBB)
      RegionShuffleSet.insert(&BB);
  }

  GlobalVariable *KeyTable = nullptr;
  AllocaInst *LocalSink = nullptr;
  bool HoistedEntry = false;
  unsigned SplitsDone = 0;
  unsigned AddedBlocks = 0;

  for (BasicBlock *BB : OrigBlocks) {
    if (F.size() >= MaxBlocks || AddedBlocks >= MaxAddedBlocks)
      break;

    // Collect splittable instructions strictly after the last AllocaInst.
    Instruction *LastAlloca = nullptr;
    if (BB == &F.getEntryBlock()) {
      for (Instruction &I : *BB) {
        if (isa<AllocaInst>(&I))
          LastAlloca = &I;
      }
    }

    SmallVector<Instruction *, 32> Splittable;
    bool PastAllocas = (LastAlloca == nullptr);
    for (Instruction &I : *BB) {
      if (!PastAllocas) {
        if (&I == LastAlloca)
          PastAllocas = true;
        continue;
      }
      if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() ||
          isa<LandingPadInst>(&I) || isa<FuncletPadInst>(&I) || isa<DbgInfoIntrinsic>(&I))
        continue;
      Splittable.push_back(&I);
    }

    if (Splittable.size() < MinInsts)
      continue;
    if (!R.chance(Prob))
      continue;

    if (BB == &F.getEntryBlock() && !HoistedEntry) {
      hoistEntryAllocas(F);
      HoistedEntry = true;
    }

    unsigned MaxPossible = static_cast<unsigned>(Splittable.size() / 2);
    unsigned NumSplits = std::min(EffMaxSplits, MaxPossible);
    if (NumSplits == 0)
      continue;
    NumSplits = 1U + static_cast<unsigned>(R.below(NumSplits));

    // Pick strictly increasing split indices in [1, Splittable.size() - 1].
    SmallVector<size_t, 8> CutIdx;
    size_t Step = Splittable.size() / (NumSplits + 1);
    if (Step == 0)
      Step = 1;
    for (unsigned K = 1; K <= NumSplits; ++K) {
      size_t Pos = K * Step;
      if (Pos >= Splittable.size())
        break;
      if (CutIdx.empty() || Pos > CutIdx.back())
        CutIdx.push_back(Pos);
    }

    BasicBlock *CurBB = BB;
    for (size_t Pos : CutIdx) {
      if (F.size() >= MaxBlocks || AddedBlocks >= MaxAddedBlocks)
        break;
      Instruction *SplitInst = Splittable[Pos];
      if (SplitInst->getParent() != CurBB)
        continue;
      BasicBlock *NextBB = CurBB->splitBasicBlock(SplitInst, CurBB->getName() + ".split");
      RegionShuffleSet.insert(NextBB);
      ++AddedBlocks;
      ++SplitsDone;

      if (OpaqueGuard && F.size() + 1 < MaxBlocks && AddedBlocks < MaxAddedBlocks) {
        if (!KeyTable)
          KeyTable = getOrCreateKeyTable(M, Seed);
        if (!LocalSink)
          LocalSink = getOrCreateLocalSink(F);

        Instruction *OldBr = CurBB->getTerminator();
        BasicBlock *DeadBB =
            BasicBlock::Create(Ctx, CurBB->getName() + ".split.dead", &F, NextBB);
        RegionShuffleSet.insert(DeadBB);

        {
          IRBuilder<> HeadB(OldBr);
          ObfGenTagger Tag(OldBr);
          Value *X = pickDominatingInt(F, *CurBB, HeadB, KeyTable, R);
          // Always FastOnly=true (no urem) to protect runtime SLA.
          Value *Pred = buildOpaqueTrue(HeadB, KeyTable, R, X, /*FastOnly=*/true);
          bool Invert = (R.below(2) != 0);
          if (Invert)
            Pred = HeadB.CreateNot(Pred);
          BranchInst::Create(Invert ? DeadBB : NextBB, Invert ? NextBB : DeadBB, Pred, OldBr);
          Tag.finish();
          OldBr->eraseFromParent();
        }

        {
          IRBuilder<> DeadB(DeadBB);
          ObfGenTagger Tag(DeadBB);
          Value *K = loadOpaqueKey(DeadB, KeyTable,
                                   static_cast<unsigned>(R.below(kKeyTableSize)),
                                   DeadB.getInt64Ty())
                         .first;
          StoreInst *St = DeadB.CreateStore(K, LocalSink);
          St->setAlignment(Align(8));
          St->setVolatile(true);
          DeadB.CreateBr(NextBB);
          Tag.finish();
        }
        ++AddedBlocks;
      }

      CurBB = NextBB;
    }
  }

  unsigned Edits = SplitsDone;
  if (DoShuffle && F.size() > 2 && (SplitsDone > 0 || Region == "all")) {
    BasicBlock &Entry = F.getEntryBlock();
    SmallVector<BasicBlock *, 64> Order;
    SmallVector<size_t, 64> ShuffleIdx;
    SmallVector<BasicBlock *, 64> ToShuffle;
    for (BasicBlock &BB : F) {
      size_t Idx = Order.size();
      Order.push_back(&BB);
      if (&BB == &Entry)
        continue;
      if (Region == "all" || RegionShuffleSet.count(&BB)) {
        ShuffleIdx.push_back(Idx);
        ToShuffle.push_back(&BB);
      }
    }
    if (ToShuffle.size() >= 2) {
      SmallVector<BasicBlock *, 64> Shuffled = ToShuffle;
      R.shuffle(Shuffled);
      if (Shuffled != ToShuffle) {
        for (size_t K = 0; K < ShuffleIdx.size(); ++K)
          Order[ShuffleIdx[K]] = Shuffled[K];
        BasicBlock *Prev = &Entry;
        for (size_t K = 1; K < Order.size(); ++K) {
          Order[K]->moveAfter(Prev);
          Prev = Order[K];
        }
        if (Edits == 0)
          Edits = 1;
      }
    }
  }

  return Edits;
}

// ---------------------------------------------------------------------------
// Pass 7: inst_sub v2 — affine | mba3 | poly_mba | cmp | shifts | all
//   params: prob=0.5, mode=all, ops=add+sub+xor+and+or+shl+icmp,
//           max=1024 (1..4096), seed, region
// ---------------------------------------------------------------------------

// 15 exhaustively verified 3-variable key-mixed linear MBA identities (zero nsw/nuw).
Value *emitMba3(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Instruction::BinaryOps Op,
                Value *X, Value *Y) {
  auto *IntTy = cast<IntegerType>(X->getType());
  Value *Z = loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy).first;
  Value *One = ConstantInt::get(IntTy, 1);
  auto Not = [&](Value *V) { return B.CreateXor(V, ConstantInt::getAllOnesValue(IntTy)); };
  auto Mul2 = [&](Value *V) { return B.CreateShl(V, One); };

  switch (Op) {
  case Instruction::Add:
    switch (R.below(3)) {
    case 0: {
      // ((x ^ z) + (y ^ z)) + 2*((x & z) + (y & z)) - 2*z
      Value *T1 = B.CreateAdd(B.CreateXor(X, Z), B.CreateXor(Y, Z));
      Value *T2 = Mul2(B.CreateAdd(B.CreateAnd(X, Z), B.CreateAnd(Y, Z)));
      return B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z));
    }
    case 1: {
      // ((x | z) + (y | z)) + ((x & z) + (y & z)) - 2*z
      Value *T1 = B.CreateAdd(B.CreateOr(X, Z), B.CreateOr(Y, Z));
      Value *T2 = B.CreateAdd(B.CreateAnd(X, Z), B.CreateAnd(Y, Z));
      return B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z));
    }
    default: {
      // (x ^ y ^ z) + 2*((x & y) | (z & (x ^ y))) - z
      Value *Xy = B.CreateXor(X, Y);
      Value *Xyz = B.CreateXor(Xy, Z);
      Value *Maj = B.CreateOr(B.CreateAnd(X, Y), B.CreateAnd(Z, Xy));
      return B.CreateSub(B.CreateAdd(Xyz, Mul2(Maj)), Z);
    }
    }
  case Instruction::Sub:
    switch (R.below(3)) {
    case 0: {
      // ((x ^ z) - (y ^ z)) + 2*((x & z) - (y & z))
      Value *T1 = B.CreateSub(B.CreateXor(X, Z), B.CreateXor(Y, Z));
      Value *T2 = Mul2(B.CreateSub(B.CreateAnd(X, Z), B.CreateAnd(Y, Z)));
      return B.CreateAdd(T1, T2);
    }
    case 1: {
      // ((x | z) - (y | z)) + ((x & z) - (y & z))
      Value *T1 = B.CreateSub(B.CreateOr(X, Z), B.CreateOr(Y, Z));
      Value *T2 = B.CreateSub(B.CreateAnd(X, Z), B.CreateAnd(Y, Z));
      return B.CreateAdd(T1, T2);
    }
    default: {
      // ((x ^ z) + (~y ^ z)) + 2*((x & z) + (~y & z)) - 2*z + 1
      Value *Ny = Not(Y);
      Value *T1 = B.CreateAdd(B.CreateXor(X, Z), B.CreateXor(Ny, Z));
      Value *T2 = Mul2(B.CreateAdd(B.CreateAnd(X, Z), B.CreateAnd(Ny, Z)));
      return B.CreateAdd(B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z)), One);
    }
    }
  case Instruction::Xor:
    switch (R.below(3)) {
    case 0: {
      // ((x ^ z) | (y ^ z)) - ((x ^ z) & (y ^ z))
      Value *Xz = B.CreateXor(X, Z);
      Value *Yz = B.CreateXor(Y, Z);
      return B.CreateSub(B.CreateOr(Xz, Yz), B.CreateAnd(Xz, Yz));
    }
    case 1: {
      // ((x ^ z) + (y ^ z)) - 2*((x ^ z) & (y ^ z))
      Value *Xz = B.CreateXor(X, Z);
      Value *Yz = B.CreateXor(Y, Z);
      return B.CreateSub(B.CreateAdd(Xz, Yz), Mul2(B.CreateAnd(Xz, Yz)));
    }
    default: {
      // (((x | y) ^ z) - ((x & y) ^ z)) + 2*(((x | y) & z) - ((x & y) & z))
      Value *OrXY = B.CreateOr(X, Y);
      Value *AndXY = B.CreateAnd(X, Y);
      Value *T1 = B.CreateSub(B.CreateXor(OrXY, Z), B.CreateXor(AndXY, Z));
      Value *T2 = Mul2(B.CreateSub(B.CreateAnd(OrXY, Z), B.CreateAnd(AndXY, Z)));
      return B.CreateAdd(T1, T2);
    }
    }
  case Instruction::And:
    switch (R.below(3)) {
    case 0: {
      // (((x | y) ^ z) - ((x ^ y) ^ z)) + 2*(((x | y) & z) - ((x ^ y) & z))
      Value *OrXY = B.CreateOr(X, Y);
      Value *XorXY = B.CreateXor(X, Y);
      Value *T1 = B.CreateSub(B.CreateXor(OrXY, Z), B.CreateXor(XorXY, Z));
      Value *T2 = Mul2(B.CreateSub(B.CreateAnd(OrXY, Z), B.CreateAnd(XorXY, Z)));
      return B.CreateAdd(T1, T2);
    }
    case 1: {
      // (((x | z) + (y | z)) + ((x & z) + (y & z)) - 2*z) - (x | y)
      Value *T1 = B.CreateAdd(B.CreateOr(X, Z), B.CreateOr(Y, Z));
      Value *T2 = B.CreateAdd(B.CreateAnd(X, Z), B.CreateAnd(Y, Z));
      Value *Sum = B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z));
      return B.CreateSub(Sum, B.CreateOr(X, Y));
    }
    default: {
      // (((x&z)|(y&z)) - ((x&z)^(y&z))) + (((x&~z)|(y&~z)) - ((x&~z)^(y&~z)))
      Value *Nz = Not(Z);
      Value *Xz = B.CreateAnd(X, Z);
      Value *Yz = B.CreateAnd(Y, Z);
      Value *Xnz = B.CreateAnd(X, Nz);
      Value *Ynz = B.CreateAnd(Y, Nz);
      Value *P1 = B.CreateSub(B.CreateOr(Xz, Yz), B.CreateXor(Xz, Yz));
      Value *P2 = B.CreateSub(B.CreateOr(Xnz, Ynz), B.CreateXor(Xnz, Ynz));
      return B.CreateAdd(P1, P2);
    }
    }
  case Instruction::Or:
    switch (R.below(3)) {
    case 0: {
      // (((x ^ y) ^ z) + ((x & y) ^ z)) + 2*(((x ^ y) & z) + ((x & y) & z)) - 2*z
      Value *XorXY = B.CreateXor(X, Y);
      Value *AndXY = B.CreateAnd(X, Y);
      Value *T1 = B.CreateAdd(B.CreateXor(XorXY, Z), B.CreateXor(AndXY, Z));
      Value *T2 = Mul2(B.CreateAdd(B.CreateAnd(XorXY, Z), B.CreateAnd(AndXY, Z)));
      return B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z));
    }
    case 1: {
      // (((x | z) + (y | z)) + ((x & z) + (y & z)) - 2*z) - (x & y)
      Value *T1 = B.CreateAdd(B.CreateOr(X, Z), B.CreateOr(Y, Z));
      Value *T2 = B.CreateAdd(B.CreateAnd(X, Z), B.CreateAnd(Y, Z));
      Value *Sum = B.CreateSub(B.CreateAdd(T1, T2), Mul2(Z));
      return B.CreateSub(Sum, B.CreateAnd(X, Y));
    }
    default: {
      // ((x | y) ^ z) + 2*((x | y) & z) - z
      Value *OrXY = B.CreateOr(X, Y);
      return B.CreateSub(B.CreateAdd(B.CreateXor(OrXY, Z), Mul2(B.CreateAnd(OrXY, Z))), Z);
    }
    }
  default:
    return B.CreateBinOp(Op, X, Y);
  }
}

// Homomorphic odd-multiplier affine wrapping (zero nsw/nuw).
Value *emitAffineOp(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Instruction::BinaryOps Op,
                    Value *X, Value *Y) {
  auto *IntTy = cast<IntegerType>(X->getType());
  unsigned W = IntTy->getBitWidth();
  uint64_t Mask = maskForWidth(W);
  uint64_t A = (R.next() | 1ULL) & Mask;
  uint64_t InvA = modInv2W(A, W);
  Value *AC = ConstantInt::get(IntTy, A);
  Value *InvAC = ConstantInt::get(IntTy, InvA);

  auto [K1, Known1] =
      loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
  auto [K2, Known2] =
      loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
  Value *OZ = B.CreateXor(K1, ConstantInt::get(IntTy, Known1));

  if (Op == Instruction::Add) {
    Value *Ex = B.CreateAdd(B.CreateMul(X, AC), K1);
    Value *Ey = B.CreateAdd(B.CreateMul(Y, AC), K2);
    APInt KnownSum = Known1 + Known2;
    Value *Sum = B.CreateSub(B.CreateAdd(Ex, Ey), ConstantInt::get(IntTy, KnownSum));
    return B.CreateMul(B.CreateXor(Sum, OZ), InvAC);
  }
  if (Op == Instruction::Sub) {
    Value *Ex = B.CreateAdd(B.CreateMul(X, AC), K1);
    Value *Ey = B.CreateAdd(B.CreateMul(Y, AC), K2);
    APInt KnownDiff = Known1 - Known2;
    Value *Diff = B.CreateSub(B.CreateSub(Ex, Ey), ConstantInt::get(IntTy, KnownDiff));
    return B.CreateMul(B.CreateXor(Diff, OZ), InvAC);
  }
  Value *RVal = B.CreateBinOp(Op, B.CreateXor(X, OZ), Y);
  Value *Enc = B.CreateXor(B.CreateAdd(B.CreateMul(RVal, AC), K2), OZ);
  return B.CreateMul(B.CreateSub(Enc, ConstantInt::get(IntTy, Known2)), InvAC);
}

// Bijective permutation polynomial P(x) = (a2*x^2 + a1*x + a0) mod 2^w with exact
// 3-step Hensel-lifted inverse P^{-1}(y) (zero nsw/nuw, defeats MBA-Blast / Z3).
Value *emitPolyMbaOp(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Instruction::BinaryOps Op,
                     Value *X, Value *Y, bool CompactBase) {
  auto *IntTy = cast<IntegerType>(X->getType());
  unsigned W = IntTy->getBitWidth();
  uint64_t Mask = maskForWidth(W);

  // Tight convergence exponent: k = max(1, ceil(w/4)) guarantees v_2(e_3) >= 4k + 3 >= w + 3 > w.
  unsigned K = std::max(1U, (W + 3U) / 4U);
  uint64_t A1 = (R.next() | 1ULL) & Mask;
  uint64_t COdd = (R.next() | 1ULL) & Mask;
  uint64_t A2 = (COdd << K) & Mask;
  uint64_t InvA1 = modInv2W(A1, W);
  uint64_t BCoef = (InvA1 * A2) & Mask;

  auto [KVal, KKnown] =
      loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
  Value *OZ = B.CreateXor(KVal, ConstantInt::get(IntTy, KKnown));

  // Base operation: full 3-var MBA in standalone mode, compact OZ-shielded op in heavy chains.
  Value *RVal = CompactBase ? B.CreateBinOp(Op, B.CreateXor(X, OZ), Y)
                            : emitMba3(B, Table, R, Op, X, Y);

  uint64_t A0Const = R.next() & Mask;
  uint64_t A0Tot = (A0Const + KKnown.getZExtValue()) & Mask;
  Value *A0Rt = B.CreateAdd(KVal, ConstantInt::get(IntTy, A0Const));

  // Horner form: P(r) = r * (a2 * r + a1) + a0_rt
  Value *T = B.CreateAdd(B.CreateMul(RVal, ConstantInt::get(IntTy, A2)),
                         ConstantInt::get(IntTy, A1));
  Value *PY = B.CreateAdd(B.CreateMul(RVal, T), A0Rt);

  // Anti-folding opaque-zero barrier prevents InstCombine/DAGCombine from canceling P^{-1}(P(r)).
  Value *PYs = B.CreateXor(PY, OZ);

  // Exact 3-step Hensel-lifted inverse P^{-1}(PYs):
  //   y' = inv(a1) * (PYs - a0_tot); x_0 = y'; x_{i+1} = y' - b * x_i^2 (i = 0,1,2)
  Value *Ym = B.CreateSub(PYs, ConstantInt::get(IntTy, A0Tot));
  Value *Yp = B.CreateMul(Ym, ConstantInt::get(IntTy, InvA1));
  Value *Cur = Yp;
  Value *BC = ConstantInt::get(IntTy, BCoef);
  for (int Step = 0; Step < 3; ++Step) {
    Value *Sq = B.CreateMul(Cur, Cur);
    Value *BSq = B.CreateMul(Sq, BC);
    Cur = B.CreateSub(Yp, BSq);
  }
  return Cur;
}

// Poison-free shift substitution (zero nsw/nuw/exact; & (W-1) ONLY for power-of-2 W).
Value *emitSafeShift(IRBuilder<> &B, GlobalVariable *Table, Rng &R, BinaryOperator *BO,
                     bool WrapAffine) {
  auto *IntTy = cast<IntegerType>(BO->getType());
  unsigned W = IntTy->getBitWidth();
  Value *X = BO->getOperand(0);
  Value *Amt = BO->getOperand(1);
  Instruction::BinaryOps Op = BO->getOpcode();

  Value *Res = nullptr;
  if (auto *C = dyn_cast<ConstantInt>(Amt)) {
    if (C->getValue().uge(W))
      return nullptr; // Original IR shift is already poison — skip!
    uint64_t CVal = C->getZExtValue();
    if (CVal >= 2) {
      // Rule S1: constant shift splitting (1 <= c1, c2 < W).
      uint64_t C1 = 1 + R.below(CVal - 1);
      uint64_t C2 = CVal - C1;
      Value *OZ = emitOpaqueZero(B, Table, R, IntTy);
      Value *T1 = B.CreateBinOp(Op, X, ConstantInt::get(IntTy, C1));
      Value *T1s = B.CreateXor(T1, OZ);
      Res = B.CreateBinOp(Op, T1s, ConstantInt::get(IntTy, C2));
    }
  }

  if (!Res) {
    // Rule S2: dynamic or small constant shift.
    Value *OZ = emitOpaqueZero(B, Table, R, IntTy);
    if (llvm::isPowerOf2_32(W)) {
      Value *AmtObf = B.CreateAnd(B.CreateXor(Amt, OZ), ConstantInt::get(IntTy, W - 1));
      Res = B.CreateBinOp(Op, X, AmtObf);
    } else {
      // Non-power-of-2 widths (e.g., i24): NEVER mask Amt with W - 1!
      Value *Xs = B.CreateXor(X, OZ);
      Res = B.CreateBinOp(Op, Xs, Amt);
    }
  }

  if (WrapAffine) {
    uint64_t Mask = maskForWidth(W);
    uint64_t A = (R.next() | 1ULL) & Mask;
    uint64_t InvA = modInv2W(A, W);
    auto [K, Known] =
        loadOpaqueKey(B, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy);
    Value *OZ = B.CreateXor(K, ConstantInt::get(IntTy, Known));
    Value *Enc = B.CreateXor(B.CreateAdd(B.CreateMul(Res, ConstantInt::get(IntTy, A)), K), OZ);
    Res = B.CreateMul(B.CreateSub(Enc, ConstantInt::get(IntTy, Known)),
                      ConstantInt::get(IntTy, InvA));
  }
  return Res;
}

// Native W-bit arithmetic icmp replacements (all 10 predicates, zero i65, zero nsw/nuw).
Value *emitArithEq(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Value *A, Value *C) {
  auto *IntTy = cast<IntegerType>(A->getType());
  unsigned W = IntTy->getBitWidth();
  Value *OZ = emitOpaqueZero(B, Table, R, IntTy);
  Value *Zero = ConstantInt::get(IntTy, 0);
  if (R.below(2) == 0) {
    Value *D = B.CreateXor(B.CreateXor(A, C), OZ);
    Value *NegD = B.CreateSub(Zero, D);
    Value *NZ = B.CreateOr(D, NegD);
    Value *MSB = B.CreateLShr(NZ, ConstantInt::get(IntTy, W - 1));
    return B.CreateICmpEQ(MSB, Zero);
  }
  Value *D = B.CreateXor(B.CreateSub(A, C), OZ);
  return B.CreateICmpEQ(D, Zero);
}

Value *emitArithUlt(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Value *A, Value *C) {
  auto *IntTy = cast<IntegerType>(A->getType());
  unsigned W = IntTy->getBitWidth();
  Value *AllOnes = ConstantInt::getAllOnesValue(IntTy);
  Value *OZ = emitOpaqueZero(B, Table, R, IntTy);
  Value *As = B.CreateXor(A, OZ);
  Value *Diff = B.CreateSub(As, C);
  Value *NotAs = B.CreateXor(As, AllOnes);
  Value *XorAC = B.CreateXor(As, C);
  Value *NotXor = B.CreateXor(XorAC, AllOnes);
  Value *Borrow = B.CreateOr(B.CreateAnd(NotAs, C), B.CreateAnd(NotXor, Diff));
  Value *Bit = B.CreateLShr(Borrow, ConstantInt::get(IntTy, W - 1));
  return B.CreateICmpNE(Bit, ConstantInt::get(IntTy, 0));
}

Value *emitArithIcmp(IRBuilder<> &B, GlobalVariable *Table, Rng &R, ICmpInst *IC) {
  Value *A = IC->getOperand(0);
  Value *C = IC->getOperand(1);
  auto *IntTy = cast<IntegerType>(A->getType());
  unsigned W = IntTy->getBitWidth();
  Value *SignMask = ConstantInt::get(IntTy, APInt::getSignMask(W));

  switch (IC->getPredicate()) {
  case CmpInst::ICMP_EQ:
    return emitArithEq(B, Table, R, A, C);
  case CmpInst::ICMP_NE:
    return B.CreateNot(emitArithEq(B, Table, R, A, C));
  case CmpInst::ICMP_ULT:
    return emitArithUlt(B, Table, R, A, C);
  case CmpInst::ICMP_UGT:
    return emitArithUlt(B, Table, R, C, A);
  case CmpInst::ICMP_UGE:
    return B.CreateNot(emitArithUlt(B, Table, R, A, C));
  case CmpInst::ICMP_ULE:
    return B.CreateNot(emitArithUlt(B, Table, R, C, A));
  case CmpInst::ICMP_SLT:
    return emitArithUlt(B, Table, R, B.CreateXor(A, SignMask), B.CreateXor(C, SignMask));
  case CmpInst::ICMP_SGT:
    return emitArithUlt(B, Table, R, B.CreateXor(C, SignMask), B.CreateXor(A, SignMask));
  case CmpInst::ICMP_SGE:
    return B.CreateNot(
        emitArithUlt(B, Table, R, B.CreateXor(A, SignMask), B.CreateXor(C, SignMask)));
  case CmpInst::ICMP_SLE:
    return B.CreateNot(
        emitArithUlt(B, Table, R, B.CreateXor(C, SignMask), B.CreateXor(A, SignMask)));
  default:
    return nullptr;
  }
}

unsigned runInstSub(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.5), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("inst_sub", Seed)));
  std::string Mode = Spec.getLowerStr("mode", "all");
  unsigned MaxOps = Spec.getU32Clamped("max", 1024, 1, 4096);
  std::string Region = parseRegion(Spec);

  std::string OpsRaw = Spec.getLowerStr("ops", "add+sub+xor+and+or+shl+icmp");
  for (char &Ch : OpsRaw) {
    if (Ch == '|' || Ch == ',')
      Ch = '+';
  }
  std::string Ops = "+" + OpsRaw + "+";

  bool DoAdd = Ops.find("+add+") != std::string::npos;
  bool DoSub = Ops.find("+sub+") != std::string::npos;
  bool DoXor = Ops.find("+xor+") != std::string::npos;
  bool DoAnd = Ops.find("+and+") != std::string::npos;
  bool DoOr = Ops.find("+or+") != std::string::npos;
  bool DoShl = Ops.find("+shl+") != std::string::npos;
  bool DoLshr = Ops.find("+lshr+") != std::string::npos;
  bool DoAshr = Ops.find("+ashr+") != std::string::npos;
  bool DoIcmp = Ops.find("+icmp+") != std::string::npos;

  bool OnlyCmp = (Mode == "cmp");
  // Multi-pass soft caps for heavy pipelines (uncapped for single/2/3-pass runs!).
  if (RunCtx.MultiPassHeavy) {
    unsigned CapDiv = RunCtx.IsPreO2Stage ? 75U : 18U;
    unsigned CapMin = RunCtx.IsPreO2Stage ? 1U : 2U;
    MaxOps = std::min<unsigned>(MaxOps, std::max<unsigned>(CapMin, RunCtx.OrigInsts / CapDiv));
  }
  unsigned PolyCap =
      RunCtx.MultiPassHeavy
          ? std::min<unsigned>(MaxOps, std::max<unsigned>(1U, RunCtx.OrigInsts / 55U))
          : MaxOps;

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only" ||
      (RunCtx.MultiPassHeavy && Region == "all")) {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  SmallVector<Instruction *, 64> Work;
  for (BasicBlock &BB : F) {
    if (!blockInRegion(BB, F, Region, LI.get()))
      continue;
    for (Instruction &I : BB) {
      if (isObfGenerated(&I))
        continue;
      if (auto *IC = dyn_cast<ICmpInst>(&I)) {
        if (DoIcmp && isSupportedIntTy(IC->getOperand(0)->getType(), 2))
          Work.push_back(IC);
        continue;
      }
      if (OnlyCmp)
        continue;
      if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
        if (!isSupportedIntTy(BO->getType(), 2))
          continue;
        switch (BO->getOpcode()) {
        case Instruction::Add: if (DoAdd) Work.push_back(BO); break;
        case Instruction::Sub: if (DoSub) Work.push_back(BO); break;
        case Instruction::Xor:
          if (DoXor && !match(BO->getOperand(1), m_AllOnes()) &&
              !match(BO->getOperand(0), m_AllOnes()))
            Work.push_back(BO);
          break;
        case Instruction::And: if (DoAnd) Work.push_back(BO); break;
        case Instruction::Or: if (DoOr) Work.push_back(BO); break;
        case Instruction::Shl: if (DoShl) Work.push_back(BO); break;
        case Instruction::LShr: if (DoLshr) Work.push_back(BO); break;
        case Instruction::AShr: if (DoAshr) Work.push_back(BO); break;
        default: break;
        }
      }
    }
  }

  GlobalVariable *Table = nullptr;
  unsigned Count = 0;
  unsigned PolyUsed = 0;

  for (Instruction *Inst : Work) {
    double EffP = effectiveLoopProb(Prob, *Inst->getParent(), Region, LI.get(), RunCtx);
    if (Count >= MaxOps || !R.chance(EffP))
      continue;

    if (auto *IC = dyn_cast<ICmpInst>(Inst)) {
      if (!Table)
        Table = getOrCreateKeyTable(M, Seed);
      IRBuilder<> B(IC);
      ObfGenTagger Tag(IC);
      Value *NewVal = emitArithIcmp(B, Table, R, IC);
      Tag.finish();
      if (!NewVal)
        continue;
      IC->replaceAllUsesWith(NewVal);
      IC->eraseFromParent();
      ++Count;
      continue;
    }

    auto *BO = cast<BinaryOperator>(Inst);
    Instruction::BinaryOps Op = BO->getOpcode();
    if (Op == Instruction::Shl || Op == Instruction::LShr || Op == Instruction::AShr) {
      if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1))) {
        if (C->getValue().uge(cast<IntegerType>(BO->getType())->getBitWidth()))
          continue; // Avoid mutating poison shifts or creating unused Table.
      }
      if (!Table)
        Table = getOrCreateKeyTable(M, Seed);
      IRBuilder<> B(BO);
      ObfGenTagger Tag(BO);
      Value *NewVal = emitSafeShift(B, Table, R, BO, /*WrapAffine=*/(Mode == "affine"));
      Tag.finish();
      if (!NewVal)
        continue;
      BO->replaceAllUsesWith(NewVal);
      BO->eraseFromParent();
      ++Count;
      continue;
    }

    if (!Table)
      Table = getOrCreateKeyTable(M, Seed);
    IRBuilder<> B(BO);
    ObfGenTagger Tag(BO);
    Value *X = BO->getOperand(0);
    Value *Y = BO->getOperand(1);
    Value *NewVal = nullptr;

    if (Mode == "affine") {
      NewVal = emitAffineOp(B, Table, R, Op, X, Y);
    } else if (Mode == "mba3") {
      NewVal = emitMba3(B, Table, R, Op, X, Y);
    } else if (Mode == "poly_mba") {
      if (PolyUsed < PolyCap) {
        NewVal = emitPolyMbaOp(B, Table, R, Op, X, Y, /*CompactBase=*/RunCtx.MultiPassHeavy);
        ++PolyUsed;
      } else {
        NewVal = emitAffineOp(B, Table, R, Op, X, Y);
      }
    } else {
      // mode=all: deterministically rotates across affine, mba3, and poly_mba!
      unsigned Kind = static_cast<unsigned>(R.below(3));
      if (Kind == 0) {
        NewVal = emitAffineOp(B, Table, R, Op, X, Y);
      } else if (Kind == 1) {
        NewVal = emitMba3(B, Table, R, Op, X, Y);
      } else if (PolyUsed < PolyCap) {
        NewVal = emitPolyMbaOp(B, Table, R, Op, X, Y, /*CompactBase=*/RunCtx.MultiPassHeavy);
        ++PolyUsed;
      } else {
        NewVal = emitAffineOp(B, Table, R, Op, X, Y);
      }
    }
    Tag.finish();
    if (!NewVal || NewVal == BO)
      continue;
    BO->replaceAllUsesWith(NewVal);
    BO->eraseFromParent();
    ++Count;
  }

  return Count;
}

// ---------------------------------------------------------------------------
// Pass 8: opaque_loop — Bounded 2r-Iteration Involutive Decoy Loop
//   params: prob=0.3, rounds=2 (1..4), max_loops=4 (1..12),
//           allow_nested=0, seed, region
// ---------------------------------------------------------------------------

unsigned runOpaqueLoop(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.3), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("opaque_loop", Seed)));
  unsigned Rounds = Spec.getU32Clamped("rounds", 2, 1, 4);
  unsigned MaxLoops = Spec.getU32Clamped("max_loops", 4, 1, 12);
  if (RunCtx.MultiPassHeavy && RunCtx.OrigInsts < 90U)
    MaxLoops = std::min(MaxLoops, 1U);
  bool AllowNested = Spec.getBool("allow_nested", false);
  std::string Region = parseRegion(Spec);

  DominatorTree DT(F);
  LoopInfo LI(DT);

  // Pre-collect at most 1 eligible live scalar integer def per original BasicBlock.
  SmallVector<Instruction *, 16> Selected;
  for (BasicBlock &BB : F) {
    if (Selected.size() >= MaxLoops)
      break;
    if (BB.isEHPad() || BB.hasAddressTaken())
      continue;
    if (!blockInRegion(BB, F, Region, &LI))
      continue;
    if (!AllowNested && LI.getLoopDepth(&BB) > 0)
      continue;

    Instruction *LastAlloca = nullptr;
    if (&BB == &F.getEntryBlock()) {
      for (Instruction &I : BB) {
        if (isa<AllocaInst>(&I))
          LastAlloca = &I;
      }
    }

    SmallVector<Instruction *, 16> Defs;
    bool PastAllocas = (LastAlloca == nullptr);
    for (Instruction &I : BB) {
      if (!PastAllocas) {
        if (&I == LastAlloca)
          PastAllocas = true;
        continue;
      }
      if (isObfGenerated(&I) || !isSupportedIntTy(I.getType(), 8) || I.use_empty())
        continue;
      if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() ||
          isa<LandingPadInst>(&I) || isa<FuncletPadInst>(&I) || isa<DbgInfoIntrinsic>(&I))
        continue;
      if (auto *CI = dyn_cast<CallInst>(&I)) {
        if (CI->isMustTailCall())
          continue;
      }
      if (!I.getNextNonDebugInstruction())
        continue;
      Defs.push_back(&I);
    }

    if (Defs.empty() || !R.chance(Prob))
      continue;
    Selected.push_back(Defs[static_cast<size_t>(R.below(Defs.size()))]);
  }

  if (Selected.empty())
    return 0;

  GlobalVariable *Table = getOrCreateKeyTable(M, Seed);
  Type *I32 = Type::getInt32Ty(Ctx);
  unsigned Count = 0;

  for (Instruction *TargetI : Selected) {
    BasicBlock *BB = TargetI->getParent();
    Instruction *SplitPt = TargetI->getNextNonDebugInstruction();
    if (!SplitPt)
      continue;

    // Collect all original uses BEFORE splitting or emitting the loop.
    SmallVector<Use *, 8> OrigUses;
    for (Use &U : TargetI->uses())
      OrigUses.push_back(&U);
    if (OrigUses.empty())
      continue;

    auto *IntTy = cast<IntegerType>(TargetI->getType());
    BasicBlock *PostBB = BB->splitBasicBlock(SplitPt, BB->getName() + ".oloop.post");
    BasicBlock *LoopBB = BasicBlock::Create(Ctx, BB->getName() + ".oloop.body", &F, PostBB);

    auto *PreBr = cast<BranchInst>(BB->getTerminator());
    PreBr->setSuccessor(0, LoopBB);

    // Pre-loop setup in BB: volatile keys + opaque trip count (2 * Rounds).
    Value *K1 = nullptr;
    Value *K2 = nullptr;
    Value *TripCount = nullptr;
    {
      IRBuilder<> PreB(PreBr);
      ObfGenTagger Tag(PreBr);
      K1 = loadOpaqueKey(PreB, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy).first;
      K2 = loadOpaqueKey(PreB, Table, static_cast<unsigned>(R.below(kKeyTableSize)), IntTy).first;
      Value *OZ32 = emitOpaqueZero(PreB, Table, R, cast<IntegerType>(I32));
      TripCount = PreB.CreateXor(PreB.getInt32(2U * Rounds), OZ32, "oloop.n");
      Tag.finish();
    }

    // LoopBB: 2*Rounds iterations of an exact involution -> AccNext == TargetI on exit.
    Value *AccNext = nullptr;
    {
      IRBuilder<> LB(LoopBB);
      ObfGenTagger Tag(LoopBB);
      PHINode *Idx = LB.CreatePHI(I32, 2, "oloop.i");
      PHINode *Acc = LB.CreatePHI(IntTy, 2, "oloop.acc");
      Idx->addIncoming(LB.getInt32(0), BB);
      Acc->addIncoming(TargetI, BB);

      unsigned Variant = static_cast<unsigned>(R.below(3));
      if (Variant == 0) {
        // Paired-step XOR: identical delta on 2k and 2k+1 cancels identically.
        Value *Pair = LB.CreateLShr(Idx, LB.getInt32(1));
        Value *PairT = LB.CreateZExtOrTrunc(Pair, IntTy);
        Value *Delta = LB.CreateXor(LB.CreateAdd(LB.CreateMul(PairT, K1), K2), K1);
        AccNext = LB.CreateXor(Acc, Delta);
      } else if (Variant == 1) {
        // Alternating add/sub: +delta on 2k, -delta on 2k+1 cancels mod 2^W.
        Value *Pair = LB.CreateLShr(Idx, LB.getInt32(1));
        Value *PairT = LB.CreateZExtOrTrunc(Pair, IntTy);
        Value *Delta = LB.CreateXor(LB.CreateAdd(LB.CreateMul(PairT, K1), K2), K1);
        Value *IsOdd = LB.CreateTrunc(LB.CreateAnd(Idx, LB.getInt32(1)), LB.getInt1Ty());
        AccNext = LB.CreateSelect(IsOdd, LB.CreateSub(Acc, Delta), LB.CreateAdd(Acc, Delta));
      } else {
        // Negate-add involution: f(x) = c - x => f(f(x)) = x mod 2^W.
        Value *C = LB.CreateXor(K1, K2);
        AccNext = LB.CreateSub(C, Acc);
      }

      Value *IdxNext = LB.CreateAdd(Idx, LB.getInt32(1));
      Idx->addIncoming(IdxNext, LoopBB);
      Acc->addIncoming(AccNext, LoopBB);

      Value *Done = LB.CreateICmpEQ(IdxNext, TripCount);
      LB.CreateCondBr(Done, PostBB, LoopBB);
      Tag.finish();
    }

    for (Use *U : OrigUses)
      U->set(AccNext);
    ++Count;
  }

  return Count;
}

// ---------------------------------------------------------------------------
// Pass 9: stack_alias — Thread-Safe Entry-Block Stack Array Pointer Aliasing
//   params: prob=0.5, slots=8 (4|8|16), decoy_reads=2 (0..4),
//           max_sites=64 (1..256), seed, region
// ---------------------------------------------------------------------------

unsigned runStackAlias(Function &F, const PassSpec &Spec, const PassRunContext &RunCtx) {
  if (!isEligibleFunction(F))
    return 0;
  double Prob = std::clamp(Spec.getDouble("prob", 0.5), 0.0, 1.0);
  if (Prob <= 0.0)
    return 0;

  Module &M = *F.getParent();
  LLVMContext &Ctx = F.getContext();
  uint64_t Seed = Spec.getU64("seed", RunCtx.GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("stack_alias", Seed)));
  uint64_t RawSlots = Spec.getU64("slots", 8);
  unsigned Slots = (RawSlots <= 4) ? 4U : ((RawSlots <= 8) ? 8U : 16U);
  unsigned DecoyReads = Spec.getU32Clamped("decoy_reads", 2, 0, 4);
  unsigned MaxSites = Spec.getU32Clamped("max_sites", 64, 1, 256);
  std::string Region = parseRegion(Spec);

  unsigned EffMaxSites =
      RunCtx.MultiPassHeavy
          ? std::min<unsigned>(MaxSites,
                               (RunCtx.OrigInsts < 90U)
                                   ? 1U
                                   : std::max<unsigned>(2U, RunCtx.OrigInsts / 32U))
          : MaxSites;

  std::unique_ptr<DominatorTree> DT;
  std::unique_ptr<LoopInfo> LI;
  if (Region == "non_loop" || Region == "loops_only" ||
      (RunCtx.MultiPassHeavy && Region == "all")) {
    DT = std::make_unique<DominatorTree>(F);
    LI = std::make_unique<LoopInfo>(*DT);
  }

  // Pre-collect selected sites strictly in program order before ANY IR mutation.
  SmallVector<Instruction *, 32> Selected;
  for (BasicBlock &BB : F) {
    if (Selected.size() >= EffMaxSites)
      break;
    if (BB.isEHPad() || !blockInRegion(BB, F, Region, LI.get()))
      continue;
    double EffP = effectiveLoopProb(Prob, BB, Region, LI.get(), RunCtx);
    for (Instruction &I : BB) {
      if (Selected.size() >= EffMaxSites)
        break;
      if (isObfGenerated(&I) || !isSupportedIntTy(I.getType(), 8) || I.use_empty())
        continue;
      if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() ||
          isa<LandingPadInst>(&I) || isa<FuncletPadInst>(&I) || isa<DbgInfoIntrinsic>(&I))
        continue;
      if (auto *CI = dyn_cast<CallInst>(&I)) {
        if (CI->isMustTailCall())
          continue;
      }
      if (!I.getNextNonDebugInstruction())
        continue;
      if (!R.chance(EffP))
        continue;
      Selected.push_back(&I);
    }
  }

  if (Selected.empty())
    return 0;

  GlobalVariable *Table = getOrCreateKeyTable(M, Seed);
  BasicBlock &Entry = F.getEntryBlock();
  Type *I64 = Type::getInt64Ty(Ctx);
  auto *ArrTy = ArrayType::get(I64, Slots);

  // Hoist existing static allocas, place [Slots x i64] at Entry.begin() (CFF-safe & TSan-clean).
  hoistEntryAllocas(F);
  auto *AliasArr = new AllocaInst(ArrTy, 0, nullptr, Align(8), "obf.alias", &*Entry.begin());

  // Deterministically initialize ALL 0..Slots-1 slots strictly after all static allocas in Entry
  // so decoy reads NEVER touch uninitialized stack memory (ASan/MSan/UBSan-clean).
  BasicBlock::iterator InitIt = hoistEntryAllocas(F);
  Instruction *InitPt = &*InitIt;
  {
    IRBuilder<> InitB(InitPt);
    ObfGenTagger Tag(InitPt);
    Value *KInit =
        loadOpaqueKey(InitB, Table, static_cast<unsigned>(R.below(kKeyTableSize)),
                      cast<IntegerType>(I64))
            .first;
    Value *KInitNot = InitB.CreateXor(KInit, ConstantInt::getAllOnesValue(I64));
    for (unsigned S = 0; S < Slots; ++S) {
      Value *ElemPtr =
          InitB.CreateInBoundsGEP(ArrTy, AliasArr, {InitB.getInt64(0), InitB.getInt64(S)});
      Value *InitVal = (S & 1U) ? KInitNot : KInit;
      StoreInst *St = InitB.CreateStore(InitVal, ElemPtr);
      St->setAlignment(Align(8));
    }
    Tag.finish();
  }

  // Per-BB opaque-zero cache: because Selected is in program order within each BB,
  // the first site in BB dominates every subsequent site in BB and stays strictly BB-local.
  DenseMap<BasicBlock *, Value *> BBOzCache;
  uint64_t SlotMask = static_cast<uint64_t>(Slots - 1U);
  unsigned Count = 0;

  for (Instruction *I : Selected) {
    Instruction *InsPt = I->getNextNonDebugInstruction();
    if (!InsPt)
      continue;

    SmallVector<Use *, 8> OrigUses;
    for (Use &U : I->uses())
      OrigUses.push_back(&U);
    if (OrigUses.empty())
      continue;

    BasicBlock *BB = I->getParent();
    auto *OrigTy = cast<IntegerType>(I->getType());

    IRBuilder<> B(InsPt);
    ObfGenTagger Tag(InsPt);

    Value *OZ = nullptr;
    auto CacheIt = BBOzCache.find(BB);
    if (CacheIt != BBOzCache.end()) {
      OZ = CacheIt->second;
    } else {
      OZ = emitOpaqueZero(B, Table, R, cast<IntegerType>(I64));
      BBOzCache[BB] = OZ;
    }

    uint64_t BaseIdx = R.below(Slots);
    Value *Slot = B.CreateAnd(B.CreateXor(B.getInt64(BaseIdx), OZ), B.getInt64(SlotMask));
    Value *SlotPtr = B.CreateInBoundsGEP(ArrTy, AliasArr, {B.getInt64(0), Slot});

    Value *Ext = (OrigTy->getBitWidth() < 64) ? B.CreateZExt(I, I64) : static_cast<Value *>(I);
    StoreInst *St = B.CreateStore(Ext, SlotPtr);
    St->setAlignment(Align(8));
    St->setVolatile(true); // Blocks GVN & DAGCombine store-to-load forwarding!

    LoadInst *Ld = B.CreateLoad(I64, SlotPtr);
    Ld->setAlignment(Align(8));
    Ld->setVolatile(true);

    Value *Mixed = Ld;
    if (DecoyReads > 0) {
      Value *DecoyAcc = nullptr;
      for (unsigned D = 1; D <= DecoyReads; ++D) {
        Value *DSlot = B.CreateAnd(B.CreateAdd(Slot, B.getInt64(D)), B.getInt64(SlotMask));
        Value *DPtr = B.CreateInBoundsGEP(ArrTy, AliasArr, {B.getInt64(0), DSlot});
        LoadInst *DLd = B.CreateLoad(I64, DPtr);
        DLd->setAlignment(Align(8));
        DecoyAcc = DecoyAcc ? B.CreateXor(DecoyAcc, DLd) : static_cast<Value *>(DLd);
      }
      Value *MaskedDecoy = B.CreateAnd(DecoyAcc, OZ); // Exact 0 at runtime, opaque to LLVM!
      Mixed = B.CreateXor(Mixed, MaskedDecoy);
    }

    Value *NewVal = (OrigTy->getBitWidth() < 64) ? B.CreateTrunc(Mixed, OrigTy) : Mixed;
    Tag.finish();

    for (Use *U : OrigUses)
      U->set(NewVal);
    ++Count;
  }

  return Count;
}

// ---------------------------------------------------------------------------
// Read-Only CFG Profile Pass (OBF_PASS_PROFILE_OUT & opt-18 obf-cfg-profile)
// ---------------------------------------------------------------------------

struct FnProfile {
  std::string Name;
  unsigned NumBlocks = 0;
  unsigned NumEdges = 0;
  unsigned Cyclomatic = 1;
  unsigned NumLoops = 0;
  unsigned MaxLoopDepth = 0;
  unsigned LoopBlocks = 0;
  unsigned NonLoopBlocks = 0;
  unsigned NumInsts = 0;
  unsigned NumIntBinops = 0;
  unsigned NumBranches = 0;
  unsigned NumSwitches = 0;
  unsigned NumConstOperands = 0;
  unsigned NumCalls = 0;
  unsigned NumStaticAllocas = 0;
  unsigned NumAllocas = 0;
  unsigned NumPhis = 0;
  unsigned NumLoads = 0;
  unsigned NumStores = 0;
  bool IsCffEligible = false;
  bool HasIndirectBr = false;
};

FnProfile collectFunctionProfile(Function &F) {
  FnProfile P;
  P.Name = F.getName().str();
  DominatorTree DT(F);
  LoopInfo LI(DT);

  P.NumBlocks = static_cast<unsigned>(F.size());
  P.NumLoops = static_cast<unsigned>(LI.getLoopsInPreorder().size());

  for (BasicBlock &BB : F) {
    unsigned Depth = LI.getLoopDepth(&BB);
    if (Depth > P.MaxLoopDepth)
      P.MaxLoopDepth = Depth;
    if (Depth > 0)
      ++P.LoopBlocks;
    else
      ++P.NonLoopBlocks;

    if (Instruction *Term = BB.getTerminator()) {
      P.NumEdges += Term->getNumSuccessors();
      if (isa<BranchInst>(Term))
        ++P.NumBranches;
      else if (isa<SwitchInst>(Term))
        ++P.NumSwitches;
      else if (isa<IndirectBrInst>(Term))
        P.HasIndirectBr = true;
    }

    for (Instruction &I : BB) {
      ++P.NumInsts;
      if (isa<PHINode>(&I))
        ++P.NumPhis;
      else if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        ++P.NumAllocas;
        if (AI->isStaticAlloca())
          ++P.NumStaticAllocas;
      } else if (isa<LoadInst>(&I))
        ++P.NumLoads;
      else if (isa<StoreInst>(&I))
        ++P.NumStores;
      else if (isa<CallBase>(&I))
        ++P.NumCalls;
      else if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
        if (BO->getType()->isIntOrIntVectorTy())
          ++P.NumIntBinops;
      }

      for (Value *Op : I.operands()) {
        if (isa<ConstantInt>(Op))
          ++P.NumConstOperands;
      }
    }
  }

  int Cyc = static_cast<int>(P.NumEdges) - static_cast<int>(P.NumBlocks) + 2;
  P.Cyclomatic = static_cast<unsigned>(std::max(1, Cyc));
  P.IsCffEligible = isCffEligible(F, 512);
  return P;
}

void writeJsonString(raw_ostream &OS, StringRef S) {
  OS << '"';
  for (unsigned char C : S) {
    switch (C) {
    case '"': OS << "\\\""; break;
    case '\\': OS << "\\\\"; break;
    case '\b': OS << "\\b"; break;
    case '\f': OS << "\\f"; break;
    case '\n': OS << "\\n"; break;
    case '\r': OS << "\\r"; break;
    case '\t': OS << "\\t"; break;
    default:
      if (C < 0x20) {
        static constexpr char kHex[] = "0123456789abcdef";
        OS << "\\u00" << kHex[(C >> 4) & 0xF] << kHex[C & 0xF];
      } else {
        OS << static_cast<char>(C);
      }
      break;
    }
  }
  OS << '"';
}

void writeProfileFields(raw_ostream &OS, const FnProfile &P, StringRef Indent) {
  OS << Indent << "\"bb_count\": " << P.NumBlocks << ",\n";
  OS << Indent << "\"num_blocks\": " << P.NumBlocks << ",\n";
  OS << Indent << "\"edge_count\": " << P.NumEdges << ",\n";
  OS << Indent << "\"num_edges\": " << P.NumEdges << ",\n";
  OS << Indent << "\"cyclomatic_complexity\": " << P.Cyclomatic << ",\n";
  OS << Indent << "\"loop_count\": " << P.NumLoops << ",\n";
  OS << Indent << "\"num_loops\": " << P.NumLoops << ",\n";
  OS << Indent << "\"max_loop_depth\": " << P.MaxLoopDepth << ",\n";
  OS << Indent << "\"loop_blocks\": " << P.LoopBlocks << ",\n";
  OS << Indent << "\"non_loop_blocks\": " << P.NonLoopBlocks << ",\n";
  OS << Indent << "\"ir_inst_count\": " << P.NumInsts << ",\n";
  OS << Indent << "\"num_insts\": " << P.NumInsts << ",\n";
  OS << Indent << "\"arith_ops\": " << P.NumIntBinops << ",\n";
  OS << Indent << "\"num_int_binops\": " << P.NumIntBinops << ",\n";
  OS << Indent << "\"branch_ops\": " << P.NumBranches << ",\n";
  OS << Indent << "\"num_branches\": " << P.NumBranches << ",\n";
  OS << Indent << "\"const_count\": " << P.NumConstOperands << ",\n";
  OS << Indent << "\"num_const_operands\": " << P.NumConstOperands << ",\n";
  OS << Indent << "\"num_switches\": " << P.NumSwitches << ",\n";
  OS << Indent << "\"num_calls\": " << P.NumCalls << ",\n";
  OS << Indent << "\"num_static_allocas\": " << P.NumStaticAllocas << ",\n";
  OS << Indent << "\"num_allocas\": " << P.NumAllocas << ",\n";
  OS << Indent << "\"num_phis\": " << P.NumPhis << ",\n";
  OS << Indent << "\"num_loads\": " << P.NumLoads << ",\n";
  OS << Indent << "\"num_stores\": " << P.NumStores << ",\n";
  OS << Indent << "\"is_cff_eligible\": " << (P.IsCffEligible ? "true" : "false") << ",\n";
  OS << Indent << "\"has_indirect_br\": " << (P.HasIndirectBr ? "true" : "false");
}

class ObfCfgProfilePass : public PassInfoMixin<ObfCfgProfilePass> {
  std::string OutPath;

public:
  explicit ObfCfgProfilePass(std::string Path) : OutPath(std::move(Path)) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    std::vector<FnProfile> Profiles;
    for (Function &F : M) {
      if (!isEligibleFunction(F))
        continue;
      Profiles.push_back(collectFunctionProfile(F));
    }

    const FnProfile *Primary = nullptr;
    for (const FnProfile &P : Profiles) {
      if (P.Name == "target_fn") {
        Primary = &P;
        break;
      }
    }
    if (!Primary && !Profiles.empty())
      Primary = &Profiles.front();

    FnProfile EmptyProfile;
    const FnProfile &Top = Primary ? *Primary : EmptyProfile;

    std::string Json;
    raw_string_ostream JS(Json);
    JS << "{\n";
    JS << "  \"plugin_version\": ";
    writeJsonString(JS, kPluginVersion);
    JS << ",\n";
    JS << "  \"function\": ";
    writeJsonString(JS, Top.Name);
    JS << ",\n";
    JS << "  \"function_name\": ";
    writeJsonString(JS, Top.Name);
    JS << ",\n";
    writeProfileFields(JS, Top, "  ");
    JS << ",\n";
    JS << "  \"functions\": {";
    if (!Profiles.empty())
      JS << "\n";
    for (size_t I = 0; I < Profiles.size(); ++I) {
      JS << "    ";
      writeJsonString(JS, Profiles[I].Name);
      JS << ": {\n";
      writeProfileFields(JS, Profiles[I], "      ");
      JS << "\n    }";
      if (I + 1 < Profiles.size())
        JS << ",";
      JS << "\n";
    }
    JS << (Profiles.empty() ? "}\n" : "  }\n");
    JS << "}\n";
    JS.flush();

    if (!OutPath.empty()) {
      std::error_code EC;
      raw_fd_ostream FileOS(OutPath, EC, sys::fs::OF_Text);
      if (EC) {
        errs() << "[ObfPassPlugin] failed to write OBF_PASS_PROFILE_OUT '"
               << OutPath << "': " << EC.message() << "\n";
      } else {
        FileOS << Json;
      }
    } else {
      errs() << Json;
    }

    return PreservedAnalyses::all();
  }

  static bool isRequired() { return true; }
};

// ---------------------------------------------------------------------------
// Module Pass Wrapper
// ---------------------------------------------------------------------------

class ObfPipelinePass : public PassInfoMixin<ObfPipelinePass> {
  std::vector<PassSpec> Pipeline;
  uint64_t GlobalSeed;
  bool ForceMultiPassHeavy;
  bool IsPreO2Stage;

public:
  ObfPipelinePass(std::vector<PassSpec> Specs, uint64_t Seed, bool Heavy = false,
                  bool PreO2 = false)
      : Pipeline(std::move(Specs)), GlobalSeed(Seed), ForceMultiPassHeavy(Heavy),
        IsPreO2Stage(PreO2) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (Pipeline.empty())
      return PreservedAnalyses::all();

    bool MultiPassHeavy = ForceMultiPassHeavy || (Pipeline.size() >= 4);
    DenseMap<Function *, unsigned> OrigInstCounts;
    for (Function &F : M) {
      if (!isEligibleFunction(F))
        continue;
      unsigned C = 0;
      for (const Instruction &I : instructions(F)) {
        (void)I;
        ++C;
      }
      OrigInstCounts[&F] = C;
    }

    bool Changed = false;
    for (const PassSpec &Spec : Pipeline) {
      unsigned Total = 0;
      for (Function &F : M) {
        if (!isEligibleFunction(F))
          continue;
        PassRunContext RunCtx;
        RunCtx.GlobalSeed = GlobalSeed;
        RunCtx.MultiPassHeavy = MultiPassHeavy;
        RunCtx.IsPreO2Stage = IsPreO2Stage;
        RunCtx.OrigInsts = OrigInstCounts.lookup(&F);

        unsigned N = 0;
        if (Spec.Name == "mba_sub")
          N = runMbaSub(F, Spec, RunCtx);
        else if (Spec.Name == "const_enc")
          N = runConstEnc(F, Spec, RunCtx);
        else if (Spec.Name == "bcf")
          N = runBcf(F, Spec, RunCtx);
        else if (Spec.Name == "cff")
          N = runCff(F, Spec, RunCtx);
        else if (Spec.Name == "ind_br")
          N = runIndBr(F, Spec, RunCtx);
        else if (Spec.Name == "bb_split")
          N = runBbSplit(F, Spec, RunCtx);
        else if (Spec.Name == "inst_sub")
          N = runInstSub(F, Spec, RunCtx);
        else if (Spec.Name == "opaque_loop")
          N = runOpaqueLoop(F, Spec, RunCtx);
        else if (Spec.Name == "stack_alias")
          N = runStackAlias(F, Spec, RunCtx);

        if (N > 0) {
          Changed = true;
          Total += N;
          if (verifyFunction(F, &errs())) {
            errs() << "[ObfPassPlugin] IR verification failed after pass '"
                   << Spec.Name << "' on function '" << F.getName() << "'\n";
            report_fatal_error("ObfPassPlugin produced invalid IR");
          }
        }
      }
      if (isVerbose())
        errs() << "[ObfPassPlugin] pass=" << Spec.Name << " edits=" << Total << "\n";
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

  static bool isRequired() { return true; }
};

} // namespace

// ---------------------------------------------------------------------------
// LLVM-18 New Pass Manager Plugin Registration
// ---------------------------------------------------------------------------

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
      LLVM_PLUGIN_API_VERSION,
      "ObfPassPlugin",
      kPluginVersion,
      [](PassBuilder &PB) {
        std::string Stage = getEnvStage();
        const char *PreEnv = std::getenv("OBF_PASS_PIPELINE_PRE_O2");
        bool HasPreEnv = (PreEnv && *PreEnv);
        const char *ProfOut = std::getenv("OBF_PASS_PROFILE_OUT");
        std::string ProfilePath = (ProfOut && *ProfOut) ? std::string(ProfOut) : std::string();

        if (Stage == "dual_stage" || HasPreEnv) {
          PB.registerPipelineStartEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = loadEnvSeed();
                auto PreSpecs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE_PRE_O2");
                auto MainSpecs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE");
                size_t TotalSteps = PreSpecs.size() + MainSpecs.size();
                for (PassSpec &S : MainSpecs) {
                  if (S.getLowerStr("stage", "") == "pre_o2")
                    PreSpecs.push_back(std::move(S));
                }
                if (!PreSpecs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(PreSpecs), Seed, TotalSteps >= 4,
                                              /*PreO2=*/true));
              });
          PB.registerOptimizerLastEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = loadEnvSeed();
                auto PreSpecs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE_PRE_O2");
                auto MainSpecs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE");
                size_t TotalSteps = PreSpecs.size() + MainSpecs.size();
                std::vector<PassSpec> PostSpecs;
                for (PassSpec &S : MainSpecs) {
                  if (S.getLowerStr("stage", "") != "pre_o2")
                    PostSpecs.push_back(std::move(S));
                }
                if (!PostSpecs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(PostSpecs), Seed, TotalSteps >= 4,
                                              /*PreO2=*/false));
              });
        } else if (Stage == "pre_o2") {
          PB.registerPipelineStartEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = loadEnvSeed();
                auto Specs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE");
                if (!Specs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(Specs), Seed, false, /*PreO2=*/true));
              });
        } else {
          // Default ("optimizer_last" or "post_o2"): execute AFTER -O2 passes.
          PB.registerOptimizerLastEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = loadEnvSeed();
                auto Specs = loadEnvPipelineFromVar("OBF_PASS_PIPELINE");
                if (!Specs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(Specs), Seed));
              });
        }

        // Read-only CFG telemetry runs AFTER obfuscation callbacks at OptimizerLastEP
        // (and runs cleanly even when OBF_PASS_PIPELINE is empty or Stage == "pre_o2").
        if (!ProfilePath.empty()) {
          PB.registerOptimizerLastEPCallback(
              [ProfilePath](ModulePassManager &MPM, OptimizationLevel) {
                MPM.addPass(ObfCfgProfilePass(ProfilePath));
              });
        }

        // Register all 9 `obf-*` / `obf_*` passes + `obf-cfg-profile` for `opt-18`.
        PB.registerPipelineParsingCallback(
            [](StringRef Name, ModulePassManager &MPM,
               ArrayRef<PassBuilder::PipelineElement>) {
              std::string LowerPrefix = asciiLower(Name.trim());
              if (!StringRef(LowerPrefix).starts_with("obf-") &&
                  !StringRef(LowerPrefix).starts_with("obf_"))
                return false;

              StringRef RawPass;
              StringRef Rest;
              char Sep = ':';
              splitPassNameAndArgs(Name, RawPass, Rest, Sep);
              if (normalizeRawName(RawPass) == "cfg_profile") {
                std::map<std::string, std::string> Params;
                parseParamPairs(Rest, Sep, Params);
                std::string Out;
                auto It = Params.find("out");
                if (It != Params.end() && !It->second.empty()) {
                  Out = It->second;
                } else if (const char *EnvOut = std::getenv("OBF_PASS_PROFILE_OUT");
                           EnvOut && *EnvOut) {
                  Out = EnvOut;
                }
                MPM.addPass(ObfCfgProfilePass(std::move(Out)));
                return true;
              }

              PassSpec Spec;
              std::string Err;
              if (!parsePassSpec(Name, Spec, Err)) {
                errs() << "[ObfPassPlugin] " << Err << "\n";
                return false;
              }
              std::vector<PassSpec> Single{std::move(Spec)};
              MPM.addPass(ObfPipelinePass(std::move(Single), loadEnvSeed()));
              return true;
            });
      }};
}
