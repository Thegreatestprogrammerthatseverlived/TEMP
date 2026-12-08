#!/usr/bin/env python3
"""Standalone experimental unsigned-64 language -> LLVM native compiler."""
from __future__ import annotations
import argparse
import ctypes
import pathlib
import re
import sys
from dataclasses import dataclass
from llvmlite import binding as llvm, ir

MASK = (1 << 64) - 1
U = ir.IntType(64)
B = ir.IntType(1)
P = U.as_pointer()
ZERO, ONE = ir.Constant(U, 0), ir.Constant(U, 1)
BUILTINS = {'len': 1, 'popcount': 1, 'clz': 1, 'ctz': 1, 'rotl': 2, 'rotr': 2, 'min': 2, 'max': 2, 'bswap': 1}
KEYWORDS = set('export fn let if else while for in return break continue u64 span'.split()) | set(BUILTINS)
TOKEN = re.compile(r'\s+|//[^\n]*|0[xX][0-9a-fA-F]+|[0-9]+|[A-Za-z_][A-Za-z_0-9]*|\.\.|==|!=|<=|>=|<<|>>|&&|\|\||[(){}\[\],;:+*/%&|^~!<>=-]')
IDENT = re.compile(r'[A-Za-z_][A-Za-z_0-9]*\Z')
PRECEDENCE = {op: i for i, ops in enumerate(('||','&&','|','^','&','== !=','< <= > >=','<< >>','+ -','* / %'),1) for op in ops.split()}

class CompileError(Exception): pass

@dataclass(frozen=True)
class Function:
    name: str
    params: tuple
    body: tuple
    exported: bool

class Parser:
    def __init__(self, source):
        self.source = source
        self.tokens = []
        pos = 0
        while pos < len(source):
            m = TOKEN.match(source, pos)
            if not m: self.fail_at(pos, f'unexpected character {source[pos]!r}')
            t = m.group()
            if not t.isspace() and not t.startswith('//'): self.tokens.append((t,pos))
            pos = m.end()
        self.tokens.append(('<eof>',pos)); self.i = 0
    def fail_at(self, pos, msg):
        line = self.source.count('\n',0,pos)+1
        col = pos-self.source.rfind('\n',0,pos)
        raise CompileError(f'{line}:{col}: {msg}')
    def fail(self,msg): self.fail_at(self.tokens[self.i][1],msg)
    def peek(self): return self.tokens[self.i][0]
    def take(self):
        t=self.peek()
        if t=='<eof>': self.fail('unexpected end of file')
        self.i+=1; return t
    def accept(self,t):
        if self.peek()==t: self.i+=1; return True
        return False
    def expect(self,t):
        if not self.accept(t): self.fail(f'expected {t!r}, got {self.peek()!r}')
    def name(self):
        t=self.peek()
        if not IDENT.fullmatch(t) or t in KEYWORDS: self.fail('expected non-reserved identifier')
        return self.take()
    def parse(self):
        funcs={}
        while self.peek()!='<eof>':
            exported=self.accept('export'); self.expect('fn'); name=self.name(); self.expect('(')
            params=[]
            if not self.accept(')'):
                while True:
                    p=self.name(); self.expect(':'); typ=self.take()
                    if typ not in ('u64','span'): self.fail('expected u64 or span')
                    if any(p==q for q,_ in params): self.fail(f'duplicate parameter {p}')
                    params.append((p,typ))
                    if self.accept(')'): break
                    self.expect(',')
            self.expect(':'); self.expect('u64')
            if name in funcs: self.fail(f'duplicate function {name}')
            funcs[name]=Function(name,tuple(params),self.block(),exported)
        if not any(f.exported for f in funcs.values()): self.fail('at least one export fn is required')
        return funcs
    def block(self):
        self.expect('{'); out=[]
        while not self.accept('}'): out.append(self.statement())
        return tuple(out)
    def statement(self):
        if self.accept('let'):
            name=self.name(); self.expect('='); x=self.expr(); self.expect(';'); return ('let',name,x)
        if self.accept('return'):
            x=self.expr(); self.expect(';'); return ('return',x)
        if self.accept('if'):
            x=self.expr(); yes=self.block(); no=self.block() if self.accept('else') else (); return ('if',x,yes,no)
        if self.accept('while'): return ('while',self.expr(),self.block())
        if self.accept('for'):
            n=self.name(); self.expect('in'); a=self.expr(); self.expect('..'); z=self.expr(); return ('for',n,a,z,self.block())
        for op in ('break','continue'):
            if self.accept(op): self.expect(';'); return (op,)
        n=self.name(); self.expect('='); x=self.expr(); self.expect(';'); return ('assign',n,x)
    def expr(self, minimum=1):
        t=self.take()
        if t in ('-','~','!','+'): x=('un',t,self.expr(11))
        elif t=='(': x=self.expr(); self.expect(')')
        elif t[0].isdigit():
            # Reject huge literals without spending time on huge integer conversion.
            digits=t[2:] if t.lower().startswith('0x') else t
            base=16 if t.lower().startswith('0x') else 10
            digits=digits.lstrip('0') or '0'
            if len(digits)>(16 if base==16 else 20): self.fail('integer literal exceeds u64')
            v=int(digits,base)
            if v>MASK: self.fail('integer literal exceeds u64')
            x=('num',v)
        elif IDENT.fullmatch(t) and (t not in KEYWORDS or t in BUILTINS):
            if self.accept('('):
                args=[]
                if not self.accept(')'):
                    while True:
                        args.append(self.expr())
                        if self.accept(')'): break
                        self.expect(',')
                x=('call',t,tuple(args))
            elif self.accept('['):
                idx=self.expr(); self.expect(']'); x=('index',t,idx)
            else: x=('var',t)
        else: self.fail(f'expected expression, got {t!r}')
        while PRECEDENCE.get(self.peek(),0)>=minimum:
            op=self.take(); x=('bin',op,x,self.expr(PRECEDENCE[op]+1))
        return x

# Separate static semantic pass: validates every source construct before optimization.
class Validator:
    def __init__(self, funcs): self.funcs=funcs
    def error(self,msg): raise CompileError(f'{self.func.name}: {msg}')
    def lookup(self,n):
        for s in reversed(self.scopes):
            if n in s: return s[n]
        self.error(f'unknown variable {n}')
    def declare(self,n,t,mutable):
        if n in self.scopes[-1]: self.error(f'duplicate local {n}')
        self.scopes[-1][n]=(t,mutable)
    def require(self,x,t='u64'):
        actual=self.expr(x)
        if actual!=t: self.error(f'expected {t}, got {actual}')
    def expr(self,x):
        k=x[0]
        if k=='num': return 'u64'
        if k=='var': return self.lookup(x[1])[0]
        if k=='un': self.require(x[2])
        elif k=='bin': self.require(x[2]); self.require(x[3])
        elif k=='index':
            if self.lookup(x[1])[0]!='span': self.error('indexing requires a span')
            self.require(x[2])
        elif k=='call':
            n,args=x[1:]
            if n in BUILTINS: types=['span'] if n=='len' else ['u64']*BUILTINS[n]
            elif n in self.funcs: types=[t for _,t in self.funcs[n].params]
            else: self.error(f'unknown function {n}')
            if len(args)!=len(types): self.error(f'{n} expects {len(types)} arguments')
            for arg,t in zip(args,types): self.require(arg,t)
        else: self.error('invalid expression')
        return 'u64'
    def block(self,body,loop=0,extra=None,root=False):
        if not root: self.scopes.append(dict(extra or {}))
        terminal=False
        for s in body:
            if terminal: self.error('unreachable statement')
            k=s[0]
            if k=='let': self.require(s[2]); self.declare(s[1],'u64',True)
            elif k=='assign':
                t,m=self.lookup(s[1])
                if t!='u64' or not m: self.error(f'{s[1]} is immutable')
                self.require(s[2])
            elif k=='return': self.require(s[1]); terminal=True
            elif k in ('break','continue'):
                if not loop: self.error(f'{k} outside loop')
                terminal=True
            elif k=='if':
                self.require(s[1]); a=self.block(s[2],loop); b=self.block(s[3],loop); terminal=a and b
            elif k=='while': self.require(s[1]); self.block(s[2],loop+1)
            elif k=='for': self.require(s[2]); self.require(s[3]); self.block(s[4],loop+1,{s[1]:('u64',False)})
        if not root: self.scopes.pop()
        return terminal
    def run(self):
        for f in self.funcs.values():
            self.func=f; self.scopes=[{}]
            for n,t in f.params: self.declare(n,t,t=='u64')
            if not self.block(f.body,root=True): self.error('function may finish without returning')

@dataclass(eq=False)
class Binding:
    typ: str
    value: object
    mutable: bool=False


def symbol(f): return 'lk_'+f.name if f.exported else 'lk.internal.'+f.name

def c(v): return ir.Constant(U,v & MASK)

def parse(source):
    try:
        f=Parser(source).parse(); Validator(f).run(); return f
    except RecursionError as e: raise CompileError('source nesting too deep') from e

class Lowerer:
    def __init__(self,funcs,triple,layout,affine=True,bounds=True):
        self.funcs=funcs; self.module=ir.Module(name='standalone'); self.module.triple=triple; self.module.data_layout=layout
        self.affine=affine; self.bounds=bounds; self.stats={'affine_reductions':0,'proven_bounds_elided':0,'quadratic_reductions':0,'xor_reductions':0,'cubic_reductions':0}; self.irfuncs={}
        for f in funcs.values():
            types=[a for _,t in f.params for a in ([U] if t=='u64' else [P,U])]
            fun=ir.Function(self.module,ir.FunctionType(U,types),name=symbol(f))
            if not f.exported: fun.linkage='internal'
            self.irfuncs[f.name]=fun
    def lookup(self,n):
        for s in reversed(self.scopes):
            if n in s: return s[n]
        raise AssertionError(n)
    def slot(self,n,v):
        p=self.alloc.alloca(U,name=n); self.b.store(v,p); return Binding('u64',p,True)
    def read(self,v): return self.b.load(v.value) if v.mutable else v.value
    def truth(self,v): return self.b.icmp_unsigned('!=',v,ZERO)
    def bool64(self,v): return self.b.zext(v,U)
    def block(self,body,scope=True):
        if scope: self.scopes.append({})
        for s in body: self.stmt(s)
        if scope: self.scopes.pop()
    def label(self,n): return self.fun.append_basic_block(n)
    def intrinsic(self,name,args):
        nm='llvm.'+name+'.i64'; fn=self.module.globals.get(nm)
        if fn is None: fn=ir.Function(self.module,ir.FunctionType(U,[a.type for a in args]),name=nm)
        return self.b.call(fn,args)
    def expr(self,x):
        k=x[0]; b=self.b
        if k=='num': return c(x[1])
        if k=='var': return self.read(self.lookup(x[1]))
        if k=='un':
            op=x[1]; v=self.expr(x[2]); return {'+':lambda:v,'-':lambda:b.sub(ZERO,v),'~':lambda:b.xor(v,c(MASK)),'!':lambda:self.bool64(b.icmp_unsigned('==',v,ZERO))}[op]()
        if k=='bin':
            op=x[1]; a=self.expr(x[2])
            if op in ('&&','||'):
                left=b.block; rhs=self.label('logic.rhs'); done=self.label('logic.done'); cond=self.truth(a)
                b.cbranch(cond,rhs,done) if op=='&&' else b.cbranch(cond,done,rhs)
                b.position_at_end(rhs); val=self.bool64(self.truth(self.expr(x[3]))); right=b.block; b.branch(done); b.position_at_end(done)
                phi=b.phi(U); phi.add_incoming(ZERO if op=='&&' else ONE,left); phi.add_incoming(val,right); return phi
            z=self.expr(x[3]); ops={'+':b.add,'-':b.sub,'*':b.mul,'&':b.and_,'|':b.or_,'^':b.xor}
            if op in ops: return ops[op](a,z)
            if op in ('<<','>>'): return (b.shl if op=='<<' else b.lshr)(a,b.and_(z,c(63)))
            if op in ('/','%'):
                nz=b.icmp_unsigned('!=',z,ZERO); divisor=b.select(nz,z,ONE)
                v=(b.udiv if op=='/' else b.urem)(a,divisor); return b.select(nz,v,ZERO)
            return self.bool64(b.icmp_unsigned(op,a,z))
        if k=='index':
            span=self.lookup(x[1]); p,n=span.value; idx=self.expr(x[2])
            if self.bounds and x[2][0]=='var' and (span,self.lookup(x[2][1])) in self.proofs:
                self.stats['proven_bounds_elided']+=1; return b.load(b.gep(p,[idx]))
            yes=self.label('index.valid'); done=self.label('index.done'); before=b.block
            b.cbranch(b.icmp_unsigned('<',idx,n),yes,done); b.position_at_end(yes); v=b.load(b.gep(p,[idx])); b.branch(done); b.position_at_end(done)
            phi=b.phi(U); phi.add_incoming(ZERO,before); phi.add_incoming(v,yes); return phi
        if k=='call':
            n,es=x[1:]; args=[self.expr(e) for e in es]
            if n=='len': return args[0][1]
            if n in ('popcount','bswap'): return self.intrinsic('ctpop' if n=='popcount' else 'bswap',args)
            if n in ('clz','ctz'): return self.intrinsic('ctlz' if n=='clz' else 'cttz',args+[ir.Constant(B,0)])
            if n in ('rotl','rotr'): return self.intrinsic('fshl' if n=='rotl' else 'fshr',[args[0],args[0],args[1]])
            if n in ('min','max'): return self.intrinsic('umin' if n=='min' else 'umax',args)
            flat=[v for arg in args for v in (arg if isinstance(arg,tuple) else (arg,))]; return b.call(self.irfuncs[n],flat)
        raise AssertionError(x)
    # Pure polynomial reductions, with exact modular arithmetic and no calls/loads
    # except immutable-in-this-loop scalar bindings. Degree is limited to three.
    def polynomial(self,x,i,acc):
        k=x[0]
        if k=='num': return (x,)
        if k=='var':
            if x[1]==i: return (('num',0),('num',1))
            return None if self.lookup(x[1]) is acc else (x,)
        if k=='un' and x[1] in ('+','-'):
            p=self.polynomial(x[2],i,acc)
            return None if p is None else tuple(('un',x[1],v) for v in p)
        if k=='bin' and x[1] in ('+','-','*'):
            a=self.polynomial(x[2],i,acc); z=self.polynomial(x[3],i,acc)
            if a is None or z is None: return None
            zero=('num',0)
            if x[1]=='*':
                if len(a)+len(z)-1>4: return None
                # Use expression DAG nodes; codegen memoizes by identity.
                out=[zero]*(len(a)+len(z)-1)
                for j,aa in enumerate(a):
                    for h,zz in enumerate(z): out[j+h]=('bin','+',out[j+h],('bin','*',aa,zz))
                return tuple(out)
            return tuple(('bin',x[1],a[j] if j<len(a) else zero,z[j] if j<len(z) else zero) for j in range(max(len(a),len(z))))
        return None
    def coefficient_ir(self,x,memo):
        key=id(x)
        if key in memo: return memo[key]
        k=x[0]; b=self.b
        if k=='num': val=c(x[1])
        elif k=='var': val=self.read(self.lookup(x[1]))
        elif k=='un':
            v=self.coefficient_ir(x[2],memo); val=v if x[1]=='+' else b.sub(ZERO,v)
        else:
            a=self.coefficient_ir(x[2],memo); z=self.coefficient_ir(x[3],memo)
            val={'+':b.add,'-':b.sub,'*':b.mul}[x[1]](a,z)
        memo[key]=val; return val
    def xor_prefix(self,n):
        # XOR of [0,n), expressed without a branch or table.
        b=self.b; bit=b.and_(n,ONE); low=b.and_(b.xor(n,b.lshr(n,ONE)),ONE)
        return b.xor(b.and_(n,b.sub(ZERO,bit)),low)
    def reduce_affine(self,s,start,end):
        if not self.affine: return False
        _,i,_,_,body=s
        if len(body)!=1 or body[0][0]!='assign': return False
        _,n,x=body[0]
        if n==i or x[0]!='bin' or x[1] not in ('+','-','^'): return False
        if x[2]==('var',n): term=x[3]
        elif x[1]!='-' and x[3]==('var',n): term=x[2]
        else: return False
        acc=self.lookup(n); b=self.b
        if x[1]=='^':
            if term==('var',i):
                delta=b.xor(self.xor_prefix(start),self.xor_prefix(end))
                delta=b.select(b.icmp_unsigned('<',start,end),delta,ZERO)
            else:
                poly=self.polynomial(term,i,acc)
                if poly is None or len(poly)!=1: return False
                val=self.coefficient_ir(poly[0],{})
                count=b.select(b.icmp_unsigned('<',start,end),b.sub(end,start),ZERO)
                delta=b.select(b.icmp_unsigned('!=',b.and_(count,ONE),ZERO),val,ZERO)
            b.store(b.xor(self.read(acc),delta),acc.value); self.stats['xor_reductions']+=1; return True
        poly=self.polynomial(term,i,acc)
        if poly is None: return False
        memo={}; coeff=[self.coefficient_ir(v,memo) for v in poly]
        count=b.select(b.icmp_unsigned('<',start,end),b.sub(end,start),ZERO)
        delta=b.mul(coeff[0],count)
        if len(coeff)>1:
            # n*(n-1)/2: n/2 times the odd member of (n,n-1).
            tri=b.mul(b.lshr(count,ONE),b.or_(b.sub(count,ONE),ONE))
            indices=b.add(b.mul(count,start),tri)
            delta=b.add(delta,b.mul(coeff[1],indices))
        if len(coeff)>2:
            # sum j^2 = triangular(n)*(2*n-1)/3. 3 is invertible mod 2^64.
            squares=b.mul(b.mul(tri,b.sub(b.shl(count,ONE),ONE)),c(pow(3,-1,1<<64)))
            start2=b.mul(start,start)
            shifted=b.add(b.add(b.mul(count,start2),b.mul(b.shl(start,ONE),tri)),squares)
            delta=b.add(delta,b.mul(coeff[2],shifted))
        if len(coeff)>3:
            # sum j^3 = triangular(n)^2; binomial shift by start.
            cubes=b.mul(tri,tri)
            shifted3=b.add(b.add(b.mul(count,b.mul(start2,start)),b.mul(c(3),b.mul(start2,tri))),b.add(b.mul(c(3),b.mul(start,squares)),cubes))
            delta=b.add(delta,b.mul(coeff[3],shifted3)); self.stats['cubic_reductions']+=1
        elif len(coeff)>2: self.stats['quadratic_reductions']+=1
        else: self.stats['affine_reductions']+=1
        op=b.sub if x[1]=='-' else b.add
        b.store(op(self.read(acc),delta),acc.value); return True
    def stmt(self,s):
        b=self.b; k=s[0]
        if k=='let': self.scopes[-1][s[1]]=self.slot(s[1],self.expr(s[2])); return
        if k=='assign': b.store(self.expr(s[2]),self.lookup(s[1]).value); return
        if k=='return': b.ret(self.expr(s[1])); return
        if k in ('break','continue'): b.branch(self.loops[-1][k=='continue']); return
        if k=='if':
            cond=self.truth(self.expr(s[1])); yes=self.label('if.yes'); no=self.label('if.no'); b.cbranch(cond,yes,no)
            b.position_at_end(yes); self.block(s[2]); y=b.block
            b.position_at_end(no); self.block(s[3]); n=b.block
            if y.is_terminated and n.is_terminated: return
            done=self.label('if.done')
            for branch in (y,n):
                if not branch.is_terminated: b.position_at_end(branch); b.branch(done)
            b.position_at_end(done); return
        if k=='while':
            head=self.label('while.head'); body=self.label('while.body'); done=self.label('while.done'); b.branch(head); b.position_at_end(head)
            cond=self.truth(self.expr(s[1])); b.cbranch(cond,body,done); b.position_at_end(body); self.loops.append((done,head)); self.block(s[2]); self.loops.pop()
            if not b.block.is_terminated: b.branch(head)
            b.position_at_end(done); return
        if k=='for':
            _,name,startx,endx,stmts=s; start=self.expr(startx); end=self.expr(endx)
            if self.reduce_affine(s,start,end): return
            proof=None
            if endx[0:2]==('call','len') and endx[2][0][0]=='var': proof=self.lookup(endx[2][0][1])
            pre=b.block; head=self.label('for.head'); body=self.label('for.body'); latch=self.label('for.latch'); done=self.label('for.done')
            b.branch(head); b.position_at_end(head); phi=b.phi(U,name=name); phi.add_incoming(start,pre); b.cbranch(b.icmp_unsigned('<',phi,end),body,done)
            b.position_at_end(body); iv=Binding('u64',phi); self.scopes.append({name:iv}); self.loops.append((done,latch))
            if proof is not None: self.proofs.add((proof,iv))
            self.block(stmts,False)
            if proof is not None: self.proofs.remove((proof,iv))
            self.scopes.pop(); self.loops.pop()
            if not b.block.is_terminated: b.branch(latch)
            b.position_at_end(latch); nxt=b.add(phi,ONE,flags=('nuw',)); b.branch(head); phi.add_incoming(nxt,latch); b.position_at_end(done); return
        raise AssertionError(s)
    def run(self):
        for f in self.funcs.values():
            self.fun=self.irfuncs[f.name]; self.scopes=[{}]; self.loops=[]; self.proofs=set(); entry=self.label('entry'); body=self.label('body'); self.alloc=ir.IRBuilder(entry); self.b=ir.IRBuilder(body); args=iter(self.fun.args)
            for n,t in f.params:
                if t=='span': self.scopes[-1][n]=Binding(t,(next(args),next(args)))
                else: self.scopes[-1][n]=self.slot(n,next(args))
            self.block(f.body,False); self.alloc.branch(body)
        return str(self.module)

class Compiler:
    def __init__(self,opt=3,native=True,affine=True,bounds=True):
        if opt not in range(4): raise ValueError('optimization level must be 0..3')
        llvm.initialize_native_target(); llvm.initialize_native_asmprinter()
        self.opt=opt; self.affine=affine and opt>0; self.bounds=bounds and opt>0
        self.triple=llvm.get_default_triple(); target=llvm.Target.from_triple(self.triple)
        self.cpu=llvm.get_host_cpu_name() if native else 'generic'; self.features=llvm.get_host_cpu_features().flatten() if native else ''
        self.tm=target.create_target_machine(cpu=self.cpu,features=self.features,opt=opt,reloc='pic')
        self.pto=llvm.create_pipeline_tuning_options(speed_level=opt)
        self.pto.loop_vectorization=opt>=2; self.pto.slp_vectorization=opt>=2; self.pto.loop_unrolling=opt>=2; self.pto.loop_interleaving=opt>=2
        self.pb=llvm.create_pass_builder(self.tm,self.pto)
    def compile(self,source):
        funcs=parse(source); lower=Lowerer(funcs,self.triple,str(self.tm.target_data),self.affine,self.bounds)
        try: raw=lower.run()
        except RecursionError as e: raise CompileError('source nesting too deep') from e
        mod=llvm.parse_assembly(raw); mod.verify()
        if self.opt:
            with self.pb.getModulePassManager() as pm: pm.run(mod,self.pb)
        mod.verify(); return Compiled(self,funcs,raw,mod,lower.stats)

class Compiled:
    def __init__(self,compiler,funcs,raw,mod,stats): self.compiler=compiler; self.funcs=funcs; self.raw=raw; self.mod=mod; self.stats=stats
    def object(self): return self.compiler.tm.emit_object(self.mod)
    def assembly(self): return self.compiler.tm.emit_assembly(self.mod)
    def jit(self): return JIT(self)

class JIT:
    def __init__(self,compiled):
        self.compiled=compiled; self.engine=llvm.create_lljit_compiler(compiled.compiler.tm)
        builder=llvm.JITLibraryBuilder().add_object_img(compiled.object())
        for f in compiled.funcs.values():
            if f.exported: builder.export_symbol(symbol(f))
        self.tracker=builder.link(self.engine,'program')
        self.functions={}
        for f in compiled.funcs.values():
            if not f.exported: continue
            argtypes=[a for _,t in f.params for a in ([ctypes.c_uint64] if t=='u64' else [ctypes.POINTER(ctypes.c_uint64),ctypes.c_uint64])]
            self.functions[f.name]=ctypes.CFUNCTYPE(ctypes.c_uint64,*argtypes)(self.tracker[symbol(f)])
    def call(self,name,*args):
        if self.engine.closed: raise RuntimeError('JIT session is closed')
        f=self.compiled.funcs.get(name)
        if f is None or not f.exported: raise ValueError(f'not an exported function: {name}')
        if len(args)!=len(f.params): raise ValueError('wrong argument count')
        flat=[]; keep=[]
        for arg,(_,t) in zip(args,f.params):
            if t=='u64':
                if not isinstance(arg,int) or not 0<=arg<=MASK: raise ValueError('expected u64 argument')
                flat.append(arg)
            else:
                vals=tuple(arg)
                if any(not isinstance(v,int) or not 0<=v<=MASK for v in vals): raise ValueError('expected span of u64')
                buf=(ctypes.c_uint64*len(vals))(*vals); keep.append(buf); flat.extend((buf,len(vals)))
        return self.functions[name](*flat)
    def close(self):
        self.functions.clear()
        if not self.tracker.closed: self.tracker.close()
        if not self.engine.closed: self.engine.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source',type=pathlib.Path); p.add_argument('-O',type=int,choices=range(4),default=3); p.add_argument('--generic',action='store_true'); p.add_argument('--no-affine',action='store_true'); p.add_argument('--no-bounds-elision',action='store_true'); p.add_argument('--emit',choices=('obj','ir','raw-ir','asm'),default='obj'); p.add_argument('-o',type=pathlib.Path); p.add_argument('--run',metavar='FUNCTION'); p.add_argument('--arg',action='append',default=[],help='u64 (decimal or 0x hex), or comma-separated span; [] empty span'); p.add_argument('--stats',action='store_true'); a=p.parse_args()
    try:
        comp=Compiler(a.O,not a.generic,not a.no_affine,not a.no_bounds_elision).compile(a.source.read_text(encoding='utf-8'))
        if a.stats: print(comp.stats,file=sys.stderr)
        if a.run:
            f=comp.funcs.get(a.run)
            if f is None or not f.exported: raise ValueError('unknown exported function')
            if len(a.arg)!=len(f.params): raise ValueError('wrong argument count')
            def number(v): return int(v,16) if v.lower().startswith('0x') else int(v,10)
            args=[number(v) if t=='u64' else ([] if v=='[]' else [number(x) for x in v.split(',')]) for v,(_,t) in zip(a.arg,f.params)]
            with comp.jit() as j: print(j.call(a.run,*args))
        if a.o or not a.run:
            output=a.o or a.source.with_suffix({'obj':'.obj' if sys.platform=='win32' else '.o','ir':'.ll','raw-ir':'.raw.ll','asm':'.s'}[a.emit])
            if output.resolve()==a.source.resolve(): raise ValueError('refusing to overwrite input source')
            if a.emit=='obj': output.write_bytes(comp.object())
            else: output.write_text({'ir':lambda:str(comp.mod),'raw-ir':lambda:comp.raw,'asm':comp.assembly}[a.emit](),encoding='utf-8')
    except (CompileError,ValueError,OSError,RuntimeError) as e: p.exit(1,f'error: {e}\n')

if __name__=='__main__': main()
