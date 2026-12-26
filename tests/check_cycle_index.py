"""Check the production transpose against dense enumeration on irregular shapes."""
from pathlib import Path
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DRIVER = r"""
#include <algorithm>
#include <bitset>
#include <random>
#include <vector>
HELPER
template<std::size_t W, std::size_t H>
bool check() {
    std::mt19937 gen(1023);
    std::vector<std::bitset<W>> src(H);
    std::vector<std::bitset<H>> actual(W), expected(W);
    for (unsigned stride : {0, 1, 7, 111, 10000}) {
        for (auto& row : src) {
            row.reset();
            for (std::size_t i=0; i<W; ++i)
                if (stride && gen()%stride == 0) row.set(i);
        }
        src.front().set(0).set(W-1);
        src.back() = src.front();
        for (std::size_t i=0; i<W; ++i) {
            actual[i].reset();
            for (std::size_t j=0; j<H; ++j) expected[i][j] = src[j][i];
        }
        pmr_index_cycles(src.data(), actual.data());
        if (actual != expected) return false;
    }
    return true;
}
int main() {
    return !(check<15, 5>() && check<256, 32>() && check<513, 65>() &&
             check<1024, 128>() && check<4097, 259>());
}
"""

for relative in ['mainQMC.hpp']:
    text = (ROOT / relative).read_text()
    start = text.index("template<std::size_t Width, std::size_t Height>")
    end = text.index('\n}', start) + 2
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "check.cpp"
        source.write_text(DRIVER.replace("HELPER", text[start:end]))
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        str(source), "-o", "check"], cwd=tmp, check=True)
        subprocess.run(["./check"], cwd=tmp, check=True)
    print("PASS", relative)
