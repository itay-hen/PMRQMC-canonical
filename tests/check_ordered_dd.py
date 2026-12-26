"""Check accelerated and reference arithmetic, including hidden recurrence state."""
from pathlib import Path
import argparse
import filecmp
from decimal import Decimal, localcontext
import os
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]

# These deterministic test inputs exercise the evaluator without sampling.
DRIVER = r"""
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
static int restored;
#include "divdiff.hpp"

std::ofstream out;
void emit(const ExExFloat &v) {
    out.write(reinterpret_cast<const char*>(&v.mantissa), sizeof(double));
    out.write(reinterpret_cast<const char*>(&v.exponent), sizeof(int));
}
void record(const divdiff &d) {
    out.write(reinterpret_cast<const char*>(&d.CurrentLength), sizeof(int));
    out.write(reinterpret_cast<const char*>(&d.s), sizeof(int));
    out.write(reinterpret_cast<const char*>(d.z), d.CurrentLength*sizeof(double));
    emit(d.expmu);
    out.write(reinterpret_cast<const char*>(&d.mu),sizeof(double));
    for (int i=0; i<=d.maxlen+extralen; ++i) emit(d.h[i]);
    for (int j=0; j<d.CurrentLength; ++j) {
        emit(d.divdiffs[j]);
        for (int k=0; k<d.s-1; ++k) emit(d.ddd[k*d.maxlen+j]);
    }
}
int main(int argc, char** argv) {
    out.open(argv[1],std::ios::binary);
    divdiff_init();
    std::mt19937_64 gen(5432);
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (double v : {0.,-0.,tiny,-tiny,std::numeric_limits<double>::min(),
                     std::numeric_limits<double>::max(),-1.0,1.0}) emit(ExExFloat(v));

    for (int i=0; i<100000; ++i) {
        std::uint64_t u=gen();
        if (((u>>52)&2047)==2047) continue;
        double v; memcpy(&v,&u,sizeof(v)); emit(ExExFloat(v));
    }
    ExExFloat a[257],b[257];
    for (int sample=0; sample<10000; ++sample) {
        int n=gen()%257;
        for (int j=0; j<=n; ++j) {
            a[j]=double(int(gen()%20001)-10000)/8192;
            b[n-j]=double(int(gen()%20001)-10000)/8192;
            int shift = sample%3==0 ? int(gen()%6001)-3000 :
                        (sample%3==1 ? (j-120)*7 : 0);
            a[j].exponent+=shift;
        }
        emit(ExExFloat::dot(a,b,n));
    }
    for (int i=0; i<=256; ++i) { a[i]=i%2 ? -1.0 : 1.0; b[i]=1.0; }
    for (int n=0; n<=256; ++n) emit(ExExFloat::dot(a,b,n));

    for (int shift : {-901,-900,900,901}) {
        for (int j=0; j<=9; ++j) { a[j]=1.0; b[j]=1.0; }
        a[1].exponent=shift+450;
        a[2]=std::nextafter(.5,1.);
        a[3]=-0.;
        a[4]=std::ldexp(1.,-53);
        for (int n : {1,7,8,9}) emit(ExExFloat::dot(a,b,n));
    }
    divdiff d(4,8);
    std::vector<double> probe(20,1.25);
    probe[2]=-0.;
    for (int size : {15,16,16,17,17,19,16}) {
        d.Rebuild(probe.data(),size,1.);
        record(d);
        for (int j : {0, size/2, size-1}) {
            probe[j]=std::nextafter(probe[j],2.);
            d.Rebuild(probe.data(),size,1.);
            record(d);
        }
        probe[2]=-probe[2];
        std::swap(probe[0],probe[2]);
        d.Rebuild(probe.data(),size,-2.);
        record(d);
    }
    std::vector<double> x(160);
    for (int t=0; t<48; ++t) {
        const int n=16+int(gen()%130);
        const double offset=t%2 ? 118508.544 : -2000.0;
        for (double &v : x) v=offset + (t%5 ? int(gen()%11)*2.75 : 0.);
        d.Rebuild(x.data(),n,1.0);
        d.Rebuild(x.data(),n,1.0);
        record(d);
        d.RemoveElement();
        d.AddElement(x[n]);
        d.RemoveValue(x[n/2]);
        record(d);
        d.Rebuild(x.data(),n,1.0);
        record(d);
        d.Rebuild(x.data(),n+2,1.0);
        record(d);
        x[3]=std::nextafter(x[3],0.);
        d.Rebuild(x.data(),n+2,1.0);
        record(d);
        d.Rebuild(x.data(),n,-1.0);
        record(d);
    }
    // Change only a suffix while retaining the same exact mean and spread.
    // The next remove/append reads hidden recurrence rows restored by the hit.
    for (int boundary : {16, 32, 64, 128}) {
        divdiff probe_dd(224, 80);
        std::vector<double> path(160);
        for (int j=0; j<160; ++j) path[j] = (j%7)*3.25 - 5;
        path[150] = 70.;
        probe_dd.Rebuild(path.data(),160,1.);
        record(probe_dd);
        std::swap(path[boundary],path[boundary+1]);
        restored = 0;
        probe_dd.Rebuild(path.data(),160,1.);
#if !defined(PMR_REFERENCE_DD) && !defined(PMR_NO_DD_PREFIX)
        if (restored != boundary) return 3;
#endif
        record(probe_dd);
        probe_dd.RemoveElement();
        probe_dd.AddElement(-20.);
        record(probe_dd);
        // Equal prefixes with different whole-list centers and scales.
        for (double tail : {71., 201., -0., 0.}) {
            path.back() = tail;
            probe_dd.Rebuild(path.data(),160,1.);
            record(probe_dd);
        }
        path[0] = -0.;
        probe_dd.Rebuild(path.data(),160,1.);
        record(probe_dd);
        path[0] = 0.;
        restored = 0;
        probe_dd.Rebuild(path.data(),160,1.);
        if (restored) return 4;
        record(probe_dd);
    }

    // Exercise both sides of the scaling bounds, cancellation, zero and
    // subnormal deltas. Emit the actual stored pair, including zero signs.
    const double deltas[] = {0., -0., tiny, -tiny, 0x1p-301, -0x1p-300,
                             0.375, -1., 1., 0x1p300, -0x1p301};
    for (int gap : {-257,-256,-201,-200,-1,0,1,200,201,256,257}) {
        for (double delta : deltas) {
            for (int n : {1, 3, 53, 1001}) {
                ExExFloat row[9];
                for (int i=0; i<=8; ++i) {
                    row[i] = (n == 1) ? 1. : (i%3 ? 0.8125 : -0.75);
                    row[i].exponent += i*gap;
                }
                ExExFloat add=row[0], remove=add, tail=add;
                if (!ExExFloat::fast_aux() ||
                    !ExExFloat::aux_step<true,false>(add,row[1],delta,1,n))
                    add = (add*n + row[1]*delta)/n;
                if (!ExExFloat::fast_aux() ||
                    !ExExFloat::aux_step<true,true>(remove,row[1],delta,1,n))
                    remove = (remove*n - row[1]*delta)/n;
                if (!ExExFloat::fast_aux() ||
                    !ExExFloat::aux_step<false,true>(tail,row[1],delta,n+1,n))
                    tail -= row[1]*delta/(n+1);
                emit(add); emit(remove); emit(tail);
                int k = ExExFloat::fast_aux() ? ExExFloat::advance_aux(row,8,0,delta) : 8;
                for (; k>0; --k) row[k-1] += row[k]*delta/k;
                for (const auto &cell : row) emit(cell);
            }
        }
    }
    for (int scale : {1, 2, 7, 16}) {
        divdiff state(48,32);
        state.AddElement(-0.,scale);
        for (double v : {0.,-0.,tiny,-tiny,0x1p-301,-0x1p-300,1./1024,-1.,0.75}) {
            state.AddElement(v);
            record(state);
            state.RemoveElement();
            record(state);
            state.AddElement(v);
        }
    }

    // Equidistant nodes have a closed form, including the confluent limit.
    for (double spacing : {0.0, 1./1024, 1., -1.}) {
        std::vector<double> grid(513);
        for (int i=0; i<=512; ++i) grid[i]=118508.5 + spacing*i;
        divdiff series(520,500);
        series.Rebuild(grid.data(),513,1.);
        const auto &v=series.divdiffs[512];
        emit(v);
        std::cout << std::setprecision(17) << spacing << " " << v.mantissa
                  << " " << v.exponent << std::endl;
    }
    divdiff_clear_up();
    out.close();
    return out ? 0 : 1;
}
"""


def check(args, wd):
    # Access fields only in the temporary test builds. Never compare padding.
    header = (ROOT / "divdiff.hpp").read_text()
    header = header.replace("private:", "public:").replace("protected:", "public:")
    # Observe actual restore lengths without instrumenting production builds.
    hook = "void restore_fresh(const Snapshot& hit) {"
    assert header.count(hook) == 1
    header = header.replace(hook, hook + " restored = int(hit.nodes.size());")
    (wd / "divdiff.hpp").write_text(header)
    (wd / "check.cpp").write_text(DRIVER)
    flags = ["-std=c++17", "-O3"]
    if args.sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    for variant, options in (("reference", ["-DPMR_REFERENCE_DD"]), ("single", ["-DPMR_NO_DD_PREFIX"]),
                             ("aux_off", ["-DPMR_REFERENCE_AUX"]),
                             ("fast", [])):
        sp.run([args.cxx, *flags, *options, "check.cpp", "-o", "check"], cwd=wd, check=True)
        result = sp.check_output(["./check", variant], cwd=wd, text=True)
        with localcontext() as ctx:
            ctx.prec = 80
            for row in result.splitlines():
                delta, m, e = row.split()
                h = Decimal(delta)
                ratio = (h.exp()-1)/h if h else Decimal(1)
                expected = Decimal("118508.5").exp() * ratio**512
                observed = Decimal.from_float(float(m)) * (Decimal(2)**int(e))
                error = abs(observed/expected-1)
                print(variant, "q=512 spacing", delta, "relative error", float(error))
                if error > Decimal("1e-10"):
                    raise RuntimeError("equidistant node check failed")
    if not all(filecmp.cmp(wd / "reference", wd / v, shallow=False) for v in ("single", "aux_off", "fast")):
        raise RuntimeError("divided-difference comparison failed")
    print("PASS", (wd / "fast").stat().st_size, "bytes of matching arithmetic and recurrence state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--sanitize", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
