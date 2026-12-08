import pathlib,sys,os,subprocess,tempfile,time,json,statistics,csv,io,shutil,math,re
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from compiler import Compiler
from baseline_v01 import Compiler as OldCompiler
from llvmlite import binding as llvm

def configure_windows_aot(comp):
    # llvmlite's default jitdefault code model forces ELF on Windows.
    # Keep the regular JIT unchanged; both benchmark backends emit native COFF.
    if llvm.get_default_triple().split('-')[0] != 'x86_64':
        raise RuntimeError('This MinGW benchmark currently requires x86-64 Windows')
    comp.triple='x86_64-w64-windows-gnu'
    target=llvm.Target.from_triple(comp.triple)
    comp.tm=target.create_target_machine(cpu=comp.cpu,features=comp.features,opt=comp.opt,reloc='pic',codemodel='small')
    comp.pb=llvm.create_pass_builder(comp.tm,comp.pto)


def main():
    gxx=shutil.which(os.environ.get('CXX','g++'))
    if not gxx: raise RuntimeError('GCC not found. Add MSYS2 UCRT64 bin to PATH or set CXX to g++.exe.')
    gxx=str(pathlib.Path(gxx).resolve())
    gcc_target=subprocess.check_output([gxx,'-dumpmachine'],text=True).strip()
    if sys.platform=='win32' and not (gcc_target.startswith('x86_64-') and 'mingw' in gcc_target):
        raise RuntimeError(f'Expected x86-64 MinGW GCC, got {gcc_target}')
    src=(ROOT/'benchmarks/kernels.lkx').read_text(); out=ROOT/'results';out.mkdir(exist_ok=True)
    flags=['-std=c++17','-O3','-march=native','-mtune=native','-flto']; commands=[]
    with tempfile.TemporaryDirectory(prefix='lkllvm-bench-') as tmp:
        d=pathlib.Path(tmp); obj=d/'llvm.o'; ab=d/'ab.o'; exe=d/('bench.exe' if sys.platform=='win32' else 'bench')
        # Use identical local filenames in both PGO builds.
        shutil.copyfile(ROOT/'benchmarks/bench.cpp',d/'bench.cpp')
        env=os.environ.copy()
        for name in ('GCOV_PREFIX','GCOV_PREFIX_STRIP','GCOV_ERROR_FILE'):
            env.pop(name,None)
        env['GCOV_EXIT_AT_ERROR']='1'
        timings={}; stats={}
        for label,options,path in [('full',{},obj),('v01',{},ab)]:
            comp=(OldCompiler if label=='v01' else Compiler)(3,**options); samples=[]
            if sys.platform=='win32': configure_windows_aot(comp)
            for _ in range(5):
                t=time.perf_counter_ns(); c=comp.compile(src)
                if label=='v01':
                    for f in c.funcs.values():
                        if f.exported: c.mod.get_function('lk_'+f.name).name='ab_'+f.name
                    c.mod.verify()
                data=c.object();samples.append((time.perf_counter_ns()-t)/1e6)
                if sys.platform=='win32' and data[:2]!=b'\x64\x86':
                    raise RuntimeError(f'{label}: expected x86-64 COFF object for MinGW')
            path.write_bytes(data);timings[label]={'median_ms':statistics.median(samples),'samples_ms':samples,'object_bytes':len(data)};stats[label]=c.stats
        def run(args):
            commands.append([str(x) for x in args]); print('RUN',' '.join(map(str,args)),flush=True)
            p=subprocess.run(args,cwd=d,env=env,text=True,capture_output=True)
            if p.stderr: print(p.stderr,end='',file=sys.stderr)
            p.check_returncode();return p.stdout,p.stderr
        base=[gxx,*flags,'bench.cpp','llvm.o','ab.o','-o',exe.name]
        # No explicit profile directory: avoid MinGW embedding C: in a profile path.
        run(base+['-fprofile-generate'])
        _,training=run([str(exe),'train'])
        if not re.search(r'training comparisons passed: 2613;',training):
            raise RuntimeError('Training did not report all 2613 comparisons')
        if re.search(r'profiling:|libgcov profiling error',training,re.I):
            raise RuntimeError('GCC reported a profile writing error')
        files=sorted(d.rglob('*.gcda'))
        if not files or any(p.stat().st_size<16 or p.read_bytes()[:4] not in (b'adcg',b'gcda') for p in files):
            raise RuntimeError('PGO training did not generate valid nonempty GCC profile files')
        print('PGO profiles:',', '.join(str(p.relative_to(d)) for p in files),flush=True)
        # Never fall back to a non-PGO baseline.
        run(base+['-fprofile-use','-Werror=missing-profile','-Werror=coverage-mismatch']); rows=[]; checks=[]
        for seed_index in range(3):
            stdout,stderr=run([str(exe),'measure',str(seed_index)])
            if not re.search(r'held-out comparisons passed: 2613;',stderr):
                raise RuntimeError('Held-out correctness comparisons incomplete')
            checks.append(stderr.strip()); batch=list(csv.reader(io.StringIO(stdout)))
            expected='affine quadratic xor_range sum dot_self count bits hash search gcd mix cubic quartic recurrence bitmask clipped_sum'.split()
            formula_names={'affine','quadratic','xor_range','cubic','quartic','recurrence','bitmask'}
            if [r[0] for r in batch if r]!=expected:
                raise RuntimeError('Missing, duplicate, or reordered benchmark workloads')
            for r in batch:
                if len(r)!=6 or int(r[1])<=0 or bool(r[5])!=(r[0] in formula_names) or any(not math.isfinite(float(v)) or float(v)<=0 for v in r[2:] if v) or not all(r[2:5]):
                    raise RuntimeError(f'Invalid timing row: {r!r}')
            rows.append(batch)
        header=['kernel','repeats','gcc_pgo_ns','llvm_ns','llvm_v01_ns','cpp_formula_ns','gcc_over_llvm','formula_over_llvm','v01_over_v02']
        with (out/'benchmark.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header)
            for i,r in enumerate(rows[0]):
                med=[statistics.median(float(run[i][j]) for run in rows) for j in (2,3,4)]
                formula=statistics.median(float(run[i][5]) for run in rows) if r[5] else None
                w.writerow([r[0],';'.join(run[i][1] for run in rows),*med,formula if formula is not None else '',round(med[0]/med[1],4),round(formula/med[1],4) if formula is not None else '',round(med[2]/med[1],4)])
                print(r[0],*[round(v,2) for v in med], 'GCC/LLVM',round(med[0]/med[1],3),'formula/LLVM',round(formula/med[1],3) if formula is not None else '-',flush=True)
        meta={'gcc':subprocess.check_output([gxx,'--version'],text=True).splitlines()[0],'llvm':llvm.llvm_version_info,'cpu':llvm.get_host_cpu_name(),'triple':comp.triple,'host_triple':llvm.get_default_triple(),'object_format':llvm.get_object_format(comp.triple),'windows_aot_code_model':'small' if sys.platform=='win32' else None,'gcc_target':gcc_target,'gcc_flags':flags+['-fprofile-use','-Werror=missing-profile','-Werror=coverage-mismatch'],'profile_files':[str(p.relative_to(d)) for p in files],'profile_file_sizes':[p.stat().st_size for p in files],'profile_generation_flags':flags+['-fprofile-generate'],'pgo_working_directory_strategy':'fresh temporary directory, relative build filenames, default GCC profile location','training':training.strip(),'held_out':checks,'compile_times':timings,'stats':stats,'commands':commands,'raw_median_rows_by_process':rows,'method':'3 processes, 9 rotated-order sample rounds each, 64 buffers, fixed repeats per kernel/process; training seed differs from held-out; each held-out process has a distinct deterministic seed.'}
        (out/'benchmark.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
