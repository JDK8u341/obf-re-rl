// SPDX-License-Identifier: Apache-2.0
//
// obf-re-rl Blue Level-2 LLVM-18 New-Pass-Manager Obfuscation Plugin.
//
// Clean-room, self-contained C++17 LLVM-18 plugin compiled via:
//   clang++ -shared -fPIC $(llvm-config-18 --cxxflags) ObfPassPlugin.cpp -o libObfPass.so
//
// Loaded via:
//   OBF_PASS_PIPELINE='mba_sub:prob=0.8:depth=2:seed=7,const_enc,bcf:prob=0.4,cff' \
//     clang -O2 -fpass-plugin=/opt/obf/libObfPass.so -fPIC -shared cand.c -o cand.so
//
// Hooks `OptimizerLastEP` by default (so passes run AFTER -O2 optimization and
// survive -O2 lowering). Optionally hooks `PipelineStartEP` if
// `OBF_PASS_STAGE=pre_o2`. Also registers `obf-mba-sub`, `obf-const-enc`,
// `obf-bcf`, `obf-cff` for `opt -load-pass-plugin=... -passes=...`.
//
// Four parameterizable, semantics-preserving IR transformation passes:
//   1. mba_sub   : Mixed Boolean-Arithmetic substitution for add/sub/xor/and/or
//   2. const_enc : Integer constant splitting via volatile key-table arithmetic
//   3. bcf       : Bogus Control Flow guarded by mathematically invariant predicates
//   4. cff       : Control-Flow Flattening into a state-variable switch dispatcher

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {

// ---------------------------------------------------------------------------
// Deterministic splitmix64 PRNG and pass pipeline parser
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
};

uint64_t fnv1a(StringRef S, uint64_t H = 1469598103934665603ULL) {
  for (unsigned char C : S) {
    H ^= C;
    H *= 1099511628211ULL;
  }
  return H;
}

struct PassSpec {
  std::string Name; // canonical: mba_sub | const_enc | bcf | cff
  std::map<std::string, std::string> Params;

  double getDouble(const char *Key, double DefaultVal) const {
    auto It = Params.find(Key);
    return It == Params.end() ? DefaultVal : std::strtod(It->second.c_str(), nullptr);
  }

  uint64_t getU64(const char *Key, uint64_t DefaultVal) const {
    auto It = Params.find(Key);
    return It == Params.end() ? DefaultVal : std::strtoull(It->second.c_str(), nullptr, 0);
  }

  std::string getStr(const char *Key, const char *DefaultVal) const {
    auto It = Params.find(Key);
    return It == Params.end() ? std::string(DefaultVal) : It->second;
  }
};

std::string canonicalPassName(StringRef Raw) {
  std::string S = Raw.trim().str();
  for (char &C : S) {
    if (C == '-')
      C = '_';
  }
  if (StringRef(S).starts_with("obf_"))
    S = S.substr(4);
  if (S == "mba_sub" || S == "mba" || S == "mbasub")
    return "mba_sub";
  if (S == "const_enc" || S == "constenc" || S == "const")
    return "const_enc";
  if (S == "bcf" || S == "bogus" || S == "bogus_cf")
    return "bcf";
  if (S == "cff" || S == "flatten" || S == "fla")
    return "cff";
  return "";
}

// Parses either "name:k=v:k=v" (env format) or "name<k=v;k=v>" (opt format).
bool parsePassSpec(StringRef Text, PassSpec &Out, std::string &Err) {
  Text = Text.trim();
  StringRef Name = Text;
  StringRef Rest;
  char Sep = ':';
  size_t Lt = Text.find('<');
  if (Lt != StringRef::npos && Text.ends_with(">")) {
    Name = Text.substr(0, Lt);
    Rest = Text.substr(Lt + 1, Text.size() - Lt - 2);
    Sep = ';';
  } else {
    auto Split = Text.split(':');
    Name = Split.first;
    Rest = Split.second;
  }
  Out.Name = canonicalPassName(Name);
  if (Out.Name.empty()) {
    Err = ("unknown obfuscation pass '" + Name + "'").str();
    return false;
  }
  while (!Rest.empty()) {
    auto Part = Rest.split(Sep);
    StringRef KV = Part.first.trim();
    Rest = Part.second;
    if (KV.empty())
      continue;
    auto Eq = KV.split('=');
    if (!Eq.first.trim().empty())
      Out.Params[Eq.first.trim().str()] = Eq.second.trim().str();
  }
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

// ---------------------------------------------------------------------------
// Module-private key table & sink (prevents DAGCombiner/ISel constant folding)
// ---------------------------------------------------------------------------

constexpr unsigned kKeyTableSize = 64;

GlobalVariable *getOrCreateKeyTable(Module &M, uint64_t Seed) {
  if (auto *G = M.getNamedGlobal(".obf.keys"))
    return G;
  LLVMContext &Ctx = M.getContext();
  Rng R(fnv1a(M.getModuleIdentifier(), Seed ^ 0xA5A5A5A5DEADBEEFULL));
  SmallVector<Constant *, kKeyTableSize> Vals;
  Type *I64 = Type::getInt64Ty(Ctx);
  for (unsigned I = 0; I < kKeyTableSize; ++I)
    Vals.push_back(ConstantInt::get(I64, R.next() | 1ULL));
  auto *ArrTy = ArrayType::get(I64, kKeyTableSize);
  return new GlobalVariable(
      M, ArrTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
      ConstantArray::get(ArrTy, Vals), ".obf.keys");
}

GlobalVariable *getOrCreateSink(Module &M) {
  if (auto *G = M.getNamedGlobal(".obf.sink"))
    return G;
  Type *I64 = Type::getInt64Ty(M.getContext());
  return new GlobalVariable(
      M, I64, /*isConstant=*/false, GlobalValue::InternalLinkage,
      ConstantInt::get(I64, 0), ".obf.sink");
}

uint64_t getKeyConstant(GlobalVariable *Table, unsigned Idx) {
  Constant *Elem = Table->getInitializer()->getAggregateElement(Idx);
  return cast<ConstantInt>(Elem)->getZExtValue();
}

// Loads a volatile 64-bit key entry, truncated to Ty, returning both the IR
// Value and its exact compile-time known APInt value.
std::pair<Value *, APInt> loadOpaqueKey(IRBuilder<> &B, GlobalVariable *Table,
                                        unsigned Idx, IntegerType *Ty) {
  Type *I64 = B.getInt64Ty();
  Value *Gep = B.CreateInBoundsGEP(Table->getValueType(), Table,
                                   {B.getInt64(0), B.getInt64(Idx)});
  LoadInst *Ld = B.CreateLoad(I64, Gep);
  Ld->setVolatile(true);
  Value *Val = Ld;
  uint64_t RawK = getKeyConstant(Table, Idx);
  unsigned W = Ty->getBitWidth();
  if (W < 64)
    Val = B.CreateTrunc(Val, Ty);
  APInt Known = W < 64 ? APInt(64, RawK).trunc(W) : APInt(64, RawK);
  return {Val, Known};
}

// Emits an opaque runtime zero of type Ty: (volatile_load(key[i]) ^ known_key[i]).
Value *emitOpaqueZero(IRBuilder<> &B, GlobalVariable *Table, Rng &R, IntegerType *Ty) {
  auto [KVal, Known] = loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), Ty);
  return B.CreateXor(KVal, ConstantInt::get(Ty, Known));
}

bool isSupportedIntTy(Type *Ty, unsigned MinWidth = 2) {
  auto *IT = dyn_cast<IntegerType>(Ty);
  return IT && IT->getBitWidth() >= MinWidth && IT->getBitWidth() <= 64;
}

bool isEligibleFunction(Function &F) {
  if (F.isDeclaration() || F.empty())
    return false;
  if (F.hasFnAttribute(Attribute::OptimizeNone))
    return false;
  if (F.getName().starts_with("asan.") || F.getName().starts_with("__asan") ||
      F.getName().starts_with("__ubsan") || F.getName().starts_with("__sanitizer"))
    return false;
  return true;
}

// ---------------------------------------------------------------------------
// Pass 1: mba_sub — Mixed Boolean-Arithmetic Substitution
//   params: prob=1.0, depth=1 (1..3), seed=0, ops=add,sub,xor, max=4096,
//           opaque_zero=1 (injects opaque zero so SelectionDAG cannot re-fold)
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

  // Exact identities in Z / 2^w Z (wrapping two's-complement arithmetic, no nsw/nuw).
  Value *expand(Instruction::BinaryOps Op, Value *X, Value *Y, unsigned Depth) {
    unsigned NextD = Depth - 1;
    auto And = [&](Value *A, Value *C) { return mkBin(Instruction::And, A, C, NextD); };
    auto Or = [&](Value *A, Value *C) { return mkBin(Instruction::Or, A, C, NextD); };
    auto Xor = [&](Value *A, Value *C) { return mkBin(Instruction::Xor, A, C, NextD); };
    auto Add = [&](Value *A, Value *C) { return mkBin(Instruction::Add, A, C, NextD); };
    auto Sub = [&](Value *A, Value *C) { return mkBin(Instruction::Sub, A, C, NextD); };

    auto *IntTy = cast<IntegerType>(X->getType());
    Value *One = ConstantInt::get(IntTy, 1);

    // Shield one operand with an opaque zero at the outermost level so LLVM's
    // x86-64 DAGCombiner cannot collapse the MBA back into a single instruction.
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

unsigned runMbaSub(Function &F, const PassSpec &Spec, uint64_t GlobalSeed) {
  if (!isEligibleFunction(F))
    return 0;
  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("mba_sub", Seed)));
  double Prob = std::clamp(Spec.getDouble("prob", 1.0), 0.0, 1.0);
  unsigned Depth = (unsigned)std::clamp<uint64_t>(Spec.getU64("depth", 1), 1, 3);
  unsigned MaxOps = (unsigned)Spec.getU64("max", 2048);
  bool UseOpaqueZero = Spec.getU64("opaque_zero", 1) != 0;
  std::string OpsRaw = Spec.getStr("ops", "add+sub+xor");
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

  SmallVector<BinaryOperator *, 64> Work;
  for (Instruction &I : instructions(F)) {
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (!BO || !isSupportedIntTy(BO->getType()))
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
      if (DoXor && !match(BO->getOperand(1), m_AllOnes()) && !match(BO->getOperand(0), m_AllOnes()))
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

  GlobalVariable *KeyTable = Work.empty() ? nullptr : getOrCreateKeyTable(M, Seed);
  unsigned Count = 0;
  for (BinaryOperator *BO : Work) {
    if (Count >= MaxOps || !R.chance(Prob))
      continue;
    IRBuilder<> B(BO);
    MbaRewriter Rewriter{B, KeyTable, R, std::max(Prob, 0.5), UseOpaqueZero};
    Value *NewVal = Rewriter.expand(BO->getOpcode(), BO->getOperand(0), BO->getOperand(1), Depth);
    if (NewVal == BO)
      continue;
    BO->replaceAllUsesWith(NewVal);
    BO->eraseFromParent();
    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Pass 2: const_enc — Integer Constant Obfuscation
//   params: prob=1.0, steps=2 (1..6), seed=0, min_abs=1, max=2048
// ---------------------------------------------------------------------------

bool canEncodeOperand(Instruction *I, unsigned OpNo) {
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
                            const APInt &Target, unsigned Steps) {
  unsigned W = Target.getBitWidth();
  auto *Ty = cast<IntegerType>(B.getIntNTy(W));
  auto [Val, Cur] = loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), Ty);

  for (unsigned Step = 1; Step <= Steps; ++Step) {
    bool IsLast = (Step == Steps);
    unsigned Op = (unsigned)R.below(3); // 0=add, 1=sub, 2=xor
    Value *Rhs = nullptr;
    APInt RhsVal(W, 0);

    if (IsLast) {
      if (Op == 0)
        RhsVal = Target - Cur;
      else if (Op == 1)
        RhsVal = Cur - Target;
      else
        RhsVal = Target ^ Cur;
      Rhs = ConstantInt::get(Ty, RhsVal);
    } else if (R.below(2)) {
      auto [KVal, KKnown] = loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), Ty);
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
    } else {
      Val = B.CreateXor(Val, Rhs);
      Cur = Cur ^ RhsVal;
    }
  }
  assert(Cur == Target && "const_enc chain must reconstruct exact constant");
  return Val;
}

unsigned runConstEnc(Function &F, const PassSpec &Spec, uint64_t GlobalSeed) {
  if (!isEligibleFunction(F))
    return 0;
  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("const_enc", Seed)));
  double Prob = std::clamp(Spec.getDouble("prob", 1.0), 0.0, 1.0);
  unsigned Steps = (unsigned)std::clamp<uint64_t>(Spec.getU64("steps", 2), 1, 6);
  unsigned MaxSites = (unsigned)Spec.getU64("max", 2048);
  uint64_t MinAbs = Spec.getU64("min_abs", 1);

  struct Site {
    Instruction *Inst;
    unsigned OpNo;
  };
  SmallVector<Site, 64> Sites;
  for (Instruction &I : instructions(F)) {
    for (unsigned Op = 0; Op < I.getNumOperands(); ++Op) {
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
      Sites.push_back({&I, Op});
    }
  }

  if (Sites.empty())
    return 0;

  GlobalVariable *Table = getOrCreateKeyTable(M, Seed);
  unsigned Count = 0;
  for (const Site &St : Sites) {
    if (Count >= MaxSites || !R.chance(Prob))
      continue;
    auto *C = cast<ConstantInt>(St.Inst->getOperand(St.OpNo));
    IRBuilder<> B(St.Inst);
    Value *Enc = buildEncodedConstant(B, Table, R, C->getValue(), Steps);
    St.Inst->setOperand(St.OpNo, Enc);
    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Pass 3: bcf — Bogus Control Flow / Mathematically Invariant Opaque Predicates
//   params: prob=0.4, junk=6 (1..24), loop=1, seed=0, min_insts=1
// ---------------------------------------------------------------------------

// Always evaluates to true (i1 1) for every possible value of X.
// Mixes X with a volatile key load so SelectionDAG cannot fold the predicate.
Value *buildOpaqueTrue(IRBuilder<> &B, GlobalVariable *Table, Rng &R, Value *X) {
  LLVMContext &Ctx = B.getContext();
  Type *I64 = Type::getInt64Ty(Ctx);
  Type *I16 = Type::getInt16Ty(Ctx);
  auto *IntTy = cast<IntegerType>(X->getType());
  auto [KV, _Known] = loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), IntTy);
  Value *V = B.CreateXor(X, KV);

  switch (R.below(5)) {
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
    // Using 16-bit zero-extended to 64-bit prevents any multiplication wrap.
    Value *T = B.CreateZExt(B.CreateZExtOrTrunc(V, I16), I64);
    Value *Sq = B.CreateMul(T, T);
    uint64_t NonRes = (R.below(3) == 0) ? 3 : ((R.below(2) == 0) ? 5 : 6);
    return B.CreateICmpNE(B.CreateURem(Sq, ConstantInt::get(I64, 7)),
                          ConstantInt::get(I64, NonRes));
  }
  case 3: {
    // (v & k) <=_u (v | k) for all bitvectors
    auto [K2, _K2Known] = loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), IntTy);
    return B.CreateICmpULE(B.CreateAnd(V, K2), B.CreateOr(V, K2));
  }
  default: {
    // (t^3 - t) == (t-1)*t*(t+1) is always divisible by 6 (t in 0..65535 -> no 64-bit overflow)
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
  for (Argument &Arg : F.args()) {
    if (isSupportedIntTy(Arg.getType()))
      Cands.push_back(&Arg);
  }
  for (PHINode &Phi : HeadBB.phis()) {
    if (isSupportedIntTy(Phi.getType()))
      Cands.push_back(&Phi);
  }
  if (Cands.empty() || R.below(100) < 40) {
    return loadOpaqueKey(B, Table, (unsigned)R.below(kKeyTableSize), B.getInt64Ty()).first;
  }
  return Cands[R.below(Cands.size())];
}

unsigned runBcf(Function &F, const PassSpec &Spec, uint64_t GlobalSeed) {
  if (!isEligibleFunction(F))
    return 0;
  Module &M = *F.getParent();
  uint64_t Seed = Spec.getU64("seed", GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("bcf", Seed)));
  double Prob = std::clamp(Spec.getDouble("prob", 0.4), 0.0, 1.0);
  unsigned JunkLen = (unsigned)std::clamp<uint64_t>(Spec.getU64("junk", 6), 1, 24);
  bool BackEdge = Spec.getU64("loop", 1) != 0;
  unsigned MinInsts = (unsigned)Spec.getU64("min_insts", 1);

  GlobalVariable *Table = getOrCreateKeyTable(M, Seed);
  GlobalVariable *Sink = getOrCreateSink(M);
  LLVMContext &Ctx = F.getContext();

  SmallVector<BasicBlock *, 32> OrigBlocks;
  for (BasicBlock &BB : F) {
    if (BB.isEHPad() || BB.hasAddressTaken())
      continue;
    OrigBlocks.push_back(&BB);
  }

  unsigned Count = 0;
  for (BasicBlock *BB : OrigBlocks) {
    if (BB->size() < MinInsts + 1)
      continue;
    // Ensure at least one block gets BCF when prob > 0 and function is tiny
    bool ForceOne = (Count == 0 && OrigBlocks.size() <= 2 && Prob > 0.0);
    if (!ForceOne && !R.chance(Prob))
      continue;

    Instruction *SplitPt = BB->getFirstNonPHIOrDbgOrLifetime();
    if (!SplitPt)
      continue;
    BasicBlock::iterator It = SplitPt->getIterator();
    while (It != BB->end() && isa<AllocaInst>(&*It))
      ++It;
    if (It == BB->end())
      continue;

    BasicBlock *Body = BB->splitBasicBlock(It, BB->getName() + ".bcf.body");
    Instruction *OldBr = BB->getTerminator();

    BasicBlock *Bogus = BasicBlock::Create(Ctx, BB->getName() + ".bcf.bogus", &F, Body);

    // Build opaque branch in head block BB
    IRBuilder<> HeadB(OldBr);
    Value *X = pickDominatingInt(F, *BB, HeadB, Table, R);
    Value *Pred = buildOpaqueTrue(HeadB, Table, R, X);
    bool Invert = (R.below(2) != 0);
    if (Invert)
      Pred = HeadB.CreateNot(Pred);
    BranchInst::Create(Invert ? Bogus : Body, Invert ? Body : Bogus, Pred, OldBr);
    OldBr->eraseFromParent();

    // Populate dead bogus block with non-elidable arithmetic & volatile sink store
    IRBuilder<> BogusB(Bogus);
    Value *Acc = pickDominatingInt(F, *BB, BogusB, Table, R);
    auto *AccTy = cast<IntegerType>(Acc->getType());
    unsigned W = AccTy->getBitWidth();
    for (unsigned I = 0; I < JunkLen; ++I) {
      Value *K = (R.below(2) != 0)
                     ? loadOpaqueKey(BogusB, Table, (unsigned)R.below(kKeyTableSize), AccTy).first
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
    BogusB.CreateStore(SinkVal, Sink)->setVolatile(true);

    if (BackEdge) {
      Value *Y = pickDominatingInt(F, *BB, BogusB, Table, R);
      Value *P2 = buildOpaqueTrue(BogusB, Table, R, Y);
      BogusB.CreateCondBr(P2, Body, Bogus);
    } else {
      BogusB.CreateBr(Body);
    }
    ++Count;
  }
  return Count;
}

// ---------------------------------------------------------------------------
// Pass 4: cff — Control-Flow Flattening (State-Variable Switch Dispatcher)
//   params: prob=1.0, seed=0, min_blocks=2, max_blocks=512, split_straight=1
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
    if (!isa<BranchInst>(Term) && !isa<SwitchInst>(Term) &&
        !isa<ReturnInst>(Term) && !isa<UnreachableInst>(Term))
      return false;
    for (Instruction &I : BB) {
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

// If -O2 unrolled/merged a function down to 1-2 blocks, split the largest block
// into 3 sequential pieces so CFF can still build a multi-state dispatcher.
void splitStraightLineForCff(Function &F, unsigned TargetBlocks) {
  while (F.size() < TargetBlocks) {
    BasicBlock *Best = nullptr;
    size_t BestCount = 0;
    for (BasicBlock &BB : F) {
      size_t NonAlloca = 0;
      for (Instruction &I : BB) {
        if (!isa<PHINode>(&I) && !isa<AllocaInst>(&I) && !I.isTerminator() && !isa<DbgInfoIntrinsic>(&I))
          ++NonAlloca;
      }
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
      if (isa<PHINode>(&I) || isa<AllocaInst>(&I) || I.isTerminator() || isa<DbgInfoIntrinsic>(&I))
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

unsigned runCff(Function &F, const PassSpec &Spec, uint64_t GlobalSeed) {
  uint64_t Seed = Spec.getU64("seed", GlobalSeed);
  Rng R(fnv1a(F.getName(), fnv1a("cff", Seed)));
  double Prob = std::clamp(Spec.getDouble("prob", 1.0), 0.0, 1.0);
  if (!R.chance(Prob))
    return 0;
  unsigned MinBlocks = (unsigned)Spec.getU64("min_blocks", 2);
  unsigned MaxBlocks = (unsigned)Spec.getU64("max_blocks", 512);
  bool SplitStraight = Spec.getU64("split_straight", 1) != 0;

  if (!isCffEligible(F, MaxBlocks))
    return 0;

  if (SplitStraight && F.size() < std::max(MinBlocks, 3U))
    splitStraightLineForCff(F, std::max(MinBlocks, 3U));

  if (F.size() < MinBlocks)
    return 0;

  LLVMContext &Ctx = F.getContext();
  Module &M = *F.getParent();
  GlobalVariable *KeyTable = getOrCreateKeyTable(M, Seed);

  // Drop lifetime intrinsics before altering CFG (pure optimization hints).
  SmallVector<Instruction *, 16> Lifetimes;
  for (Instruction &I : instructions(F)) {
    if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
      if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
          II->getIntrinsicID() == Intrinsic::lifetime_end)
        Lifetimes.push_back(II);
    }
  }
  for (Instruction *I : Lifetimes)
    I->eraseFromParent();

  BasicBlock &Entry = F.getEntryBlock();

  // Split Entry right after static allocas so Entry holds only allocas + state init.
  BasicBlock::iterator AfterAllocas = Entry.begin();
  while (AfterAllocas != Entry.end() && isa<AllocaInst>(&*AfterAllocas))
    ++AfterAllocas;
  BasicBlock *FirstBB = Entry.splitBasicBlock(AfterAllocas, "cff.first");

  // Demote all PHIs and cross-block SSA values to stack slots in Entry.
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

  // Collect all blocks to flatten (every block except Entry).
  SmallVector<BasicBlock *, 32> Flattened;
  for (BasicBlock &BB : F) {
    if (&BB != &Entry)
      Flattened.push_back(&BB);
  }
  if (Flattened.size() < 2)
    return 0;

  // Allocate state variable in Entry and construct the switch dispatcher.
  auto *I32 = Type::getInt32Ty(Ctx);
  auto *StateVar = new AllocaInst(I32, 0, nullptr, Align(4), "cff.state", AllocaPt);

  BasicBlock *Dispatch = BasicBlock::Create(Ctx, "cff.dispatch", &F);
  BasicBlock *DefaultDead = BasicBlock::Create(Ctx, "cff.default", &F);
  new UnreachableInst(Ctx, DefaultDead);

  // Pick unique randomized 32-bit state IDs and a volatile mask key.
  unsigned MaskKeyIdx = (unsigned)R.below(kKeyTableSize);
  uint32_t MaskConst = (uint32_t)getKeyConstant(KeyTable, MaskKeyIdx);

  std::map<BasicBlock *, uint32_t> StateIds;
  std::set<uint32_t> UsedIds;
  for (BasicBlock *BB : Flattened) {
    uint32_t Id = 0;
    do {
      Id = (uint32_t)R.next();
    } while (!UsedIds.insert(Id).second);
    StateIds[BB] = Id;
  }

  // Entry initializes state to (StateIds[FirstBB] ^ MaskConst) and jumps to Dispatch.
  {
    Instruction *OldEntryBr = Entry.getTerminator();
    IRBuilder<> EB(OldEntryBr);
    auto *InitStore = EB.CreateStore(
        ConstantInt::get(I32, StateIds[FirstBB] ^ MaskConst), StateVar);
    InitStore->setVolatile(true);
    EB.CreateBr(Dispatch);
    OldEntryBr->eraseFromParent();
  }

  // Dispatcher loads state, XORs with volatile key, switches on real state ID.
  {
    IRBuilder<> DB(Dispatch);
    LoadInst *CurRaw = DB.CreateLoad(I32, StateVar, "cff.raw");
    CurRaw->setVolatile(true);
    Value *MaskVal = loadOpaqueKey(DB, KeyTable, MaskKeyIdx, I32).first;
    Value *CurState = DB.CreateXor(CurRaw, MaskVal, "cff.cur");
    SwitchInst *Sw = DB.CreateSwitch(CurState, DefaultDead, (unsigned)Flattened.size());
    for (BasicBlock *BB : Flattened)
      Sw->addCase(ConstantInt::get(I32, StateIds[BB]), BB);
  }

  // Rewrite terminators of flattened blocks to update state and jump to Dispatch.
  auto EncodedId = [&](BasicBlock *Target) -> ConstantInt * {
    return ConstantInt::get(I32, StateIds[Target] ^ MaskConst);
  };

  for (BasicBlock *BB : Flattened) {
    Instruction *Term = BB->getTerminator();
    if (auto *Br = dyn_cast<BranchInst>(Term)) {
      IRBuilder<> TB(Br);
      if (Br->isUnconditional()) {
        BasicBlock *Succ = Br->getSuccessor(0);
        auto *St = TB.CreateStore(EncodedId(Succ), StateVar);
        St->setVolatile(true);
        TB.CreateBr(Dispatch);
      } else {
        BasicBlock *TrueBB = Br->getSuccessor(0);
        BasicBlock *FalseBB = Br->getSuccessor(1);
        Value *Next = TB.CreateSelect(Br->getCondition(), EncodedId(TrueBB), EncodedId(FalseBB));
        auto *St = TB.CreateStore(Next, StateVar);
        St->setVolatile(true);
        TB.CreateBr(Dispatch);
      }
      Br->eraseFromParent();
    } else if (auto *Sw = dyn_cast<SwitchInst>(Term)) {
      // Route each distinct switch target through a tiny state-setting trampoline.
      std::map<BasicBlock *, BasicBlock *> Trampolines;
      auto GetTramp = [&](BasicBlock *Target) -> BasicBlock * {
        auto It = Trampolines.find(Target);
        if (It != Trampolines.end())
          return It->second;
        BasicBlock *Tr = BasicBlock::Create(Ctx, BB->getName() + ".cff.sw", &F, Dispatch);
        IRBuilder<> TrB(Tr);
        auto *St = TrB.CreateStore(EncodedId(Target), StateVar);
        St->setVolatile(true);
        TrB.CreateBr(Dispatch);
        Trampolines[Target] = Tr;
        return Tr;
      };
      Sw->setDefaultDest(GetTramp(Sw->getDefaultDest()));
      for (auto &Case : Sw->cases())
        Case.setSuccessor(GetTramp(Case.getCaseSuccessor()));
    }
    // ReturnInst and UnreachableInst stay intact.
  }

  return (unsigned)Flattened.size();
}

// ---------------------------------------------------------------------------
// Module Pass Wrapper
// ---------------------------------------------------------------------------

class ObfPipelinePass : public PassInfoMixin<ObfPipelinePass> {
  std::vector<PassSpec> Pipeline;
  uint64_t GlobalSeed;

public:
  ObfPipelinePass(std::vector<PassSpec> Specs, uint64_t Seed)
      : Pipeline(std::move(Specs)), GlobalSeed(Seed) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (Pipeline.empty())
      return PreservedAnalyses::all();

    bool Changed = false;
    for (const PassSpec &Spec : Pipeline) {
      unsigned Total = 0;
      for (Function &F : M) {
        if (!isEligibleFunction(F))
          continue;
        unsigned N = 0;
        if (Spec.Name == "mba_sub")
          N = runMbaSub(F, Spec, GlobalSeed);
        else if (Spec.Name == "const_enc")
          N = runConstEnc(F, Spec, GlobalSeed);
        else if (Spec.Name == "bcf")
          N = runBcf(F, Spec, GlobalSeed);
        else if (Spec.Name == "cff")
          N = runCff(F, Spec, GlobalSeed);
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

std::vector<PassSpec> loadEnvPipeline(uint64_t &SeedOut) {
  const char *SeedStr = std::getenv("OBF_PASS_SEED");
  SeedOut = SeedStr ? std::strtoull(SeedStr, nullptr, 0) : 0ULL;
  const char *PipeStr = std::getenv("OBF_PASS_PIPELINE");
  if (!PipeStr || !*PipeStr)
    return {};
  std::vector<PassSpec> Specs;
  std::string Err;
  if (!parsePipelineString(PipeStr, Specs, Err)) {
    errs() << "[ObfPassPlugin] invalid OBF_PASS_PIPELINE: " << Err << "\n";
    report_fatal_error(StringRef(Err));
  }
  return Specs;
}

std::string getEnvStage() {
  const char *St = std::getenv("OBF_PASS_STAGE");
  return (St && *St) ? std::string(St) : std::string("optimizer_last");
}

} // namespace

// ---------------------------------------------------------------------------
// LLVM-18 New Pass Manager Plugin Registration
// ---------------------------------------------------------------------------

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
      LLVM_PLUGIN_API_VERSION,
      "ObfPassPlugin",
      "0.2.0",
      [](PassBuilder &PB) {
        std::string Stage = getEnvStage();
        if (Stage == "pre_o2") {
          PB.registerPipelineStartEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = 0;
                auto Specs = loadEnvPipeline(Seed);
                if (!Specs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(Specs), Seed));
              });
        } else {
          // Default ("optimizer_last" or "post_o2"): execute AFTER -O2 passes
          // so the optimizer cannot simplify our obfuscation away.
          PB.registerOptimizerLastEPCallback(
              [](ModulePassManager &MPM, OptimizationLevel) {
                uint64_t Seed = 0;
                auto Specs = loadEnvPipeline(Seed);
                if (!Specs.empty())
                  MPM.addPass(ObfPipelinePass(std::move(Specs), Seed));
              });
        }

        // Also register explicit pass names for `opt -load-pass-plugin=... -passes=...`.
        PB.registerPipelineParsingCallback(
            [](StringRef Name, ModulePassManager &MPM,
               ArrayRef<PassBuilder::PipelineElement>) {
              if (!Name.starts_with("obf-") && !Name.starts_with("obf_"))
                return false;
              PassSpec Spec;
              std::string Err;
              if (!parsePassSpec(Name, Spec, Err)) {
                errs() << "[ObfPassPlugin] " << Err << "\n";
                return false;
              }
              std::vector<PassSpec> Single{std::move(Spec)};
              MPM.addPass(ObfPipelinePass(std::move(Single), 0));
              return true;
            });
      }};
}
