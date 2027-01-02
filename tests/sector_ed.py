from pathlib import Path
import re, shutil, subprocess, tempfile, os, sys
import numpy as np

root=Path(__file__).resolve().parents[1]
beta=.45
# Construct the Heisenberg Hamiltonian independently in the six-state sector.
states=[x for x in range(16) if bin(x).count("1")==2]
h=np.zeros((6,6))
terms=[]
for i in range(4):
    j=(i+1)%4
    for p in "XYZ":
        terms.append(f"1 {i+1} {p} {j+1} {p}\n")
    for a,x in enumerate(states):
        if ((x>>i)^(x>>j))&1:
            h[a,a]-=1
            h[states.index(x^(1<<i)^(1<<j)),a]+=2
        else:
            h[a,a]+=1
e,u=np.linalg.eigh(h)
w=np.exp(-beta*e)
w/=w.sum()
target=np.array([w@e,np.diag(h)@((u*u)@w)])
driver=r'''
#include "mainQMC.hpp"
int main() {
    divdiff_init();
    divdiff dd(q+4,500),ddfs(q+4,500),dd1(q+4,500),dd2(q+4,500);
    d=&dd; dfs=&ddfs; ds1=&dd1; ds2=&dd2;
    for(int seed=1;seed<=64;++seed){
        rng.seed(seed); init(); update();
        if(lattice.count()!=N/2) return 2;
    }
    for(int seed=10;seed<20;++seed){
        rng.seed(seed); init();
        double energy=0,diag=0;
        for(int k=-5000;k<100000;++k){
            update();
            if(lattice.count()!=N/2 || qmax_achieved) return 3;
            if(k>=0){ energy+=measure_H(); diag+=currEnergy; }
        }
        std::cout<<std::setprecision(12)<<energy/100000<<" "<<diag/100000<<"\n";
    }
}
'''
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder)
    for file in root.glob('*.hpp'):
        shutil.copy(file,p)
    shutil.copy(root/'prepare.cpp',p)
    par=p/'parameters.hpp'
    par.write_text(re.sub(r'^#define beta\s+.*',f'#define beta {beta}',par.read_text(),flags=re.M))
    (p/'probe.cpp').write_text(driver)
    (p/'H').write_text(''.join(terms))
    build=[os.getenv('CXX','c++'),'-std=c++17','-O2','-w']
    subprocess.run(build+['prepare.cpp','-o','prepare'],cwd=p,check=True)
    subprocess.run(['./prepare','H'],cwd=p,check=True,stdout=subprocess.DEVNULL)
    cases={'ordinary':[], 'worm':['-DWORM_UPDATE']}
    if (p/'timed_block.hpp').exists():
        cases['timed']=['-DTIMED_BLOCK','-DTIMED_BLOCK_PERIOD=1','-DTIMED_BLOCK_DRAWS=1']
    if len(sys.argv)>1:
        lib=Path(sys.argv[1]).resolve()
        cases={'v37':['-DPMR_V37','-I'+str(lib),str(lib/'closed_proposal.cpp')]}
    for name,flags in cases.items():
        subprocess.run(build+['-DINIT_SZ0','-DNO_SPIN_FLIP','probe.cpp','-o','test']+flags,cwd=p,check=True)
        x=np.fromstring(subprocess.check_output(['./test'],cwd=p,text=True),sep=' ').reshape(10,2)
        se=x.std(0,ddof=1)/np.sqrt(len(x))
        print(name,'mean',x.mean(0),'ED',target,'SE',se,flush=True)
        assert np.all(se>0) and np.all(abs(x.mean(0)-target)<6*se)
