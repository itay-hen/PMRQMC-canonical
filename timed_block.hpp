//
// Timed block heat bath for PMR walks (opt-in, compile with -DTIMED_BLOCK).
//
// The closed walk is lifted to event times drawn from their exact conditional law. The history of a small
// block of spins is then redrawn given the history of all other spins: virtual events are added at a rate
// that makes the total diagonal rate constant, and the block states on the resulting grid are resampled from
// the product of transfer matrices with periodic closure. The times are discarded afterwards. The construction
// follows trajectory.hpp of itay-hen/upmr-qmc; it targets the product of |d_k| and the time-ordered
// exponential weight. When the code samples |Re(prod d_k)| and some coefficient is complex, each block draw
// is accepted with the ratio of |cos(phase)|, which restores the code's own weight.
//
// With -DDEFECT the walk runs from y to P_tau y. The same update applies: the block's chain then ends in its
// start state shifted by the part of tau inside the block, instead of closing on itself.
//
// Options: TIMED_BLOCK_CAP (largest block dimension, default 4: single spins and pairs),
// TIMED_BLOCK_PERIOD (ordinary updates between calls, default N), TIMED_BLOCK_DRAWS (block draws per call,
// default N), TIMED_BLOCK_SLACK (extra virtual rate, default 1), TIMED_BLOCK_ONLY (no ordinary updates).
//

#ifndef TIMED_BLOCK_CAP
#define TIMED_BLOCK_CAP 4
#endif
#ifndef TIMED_BLOCK_PERIOD
#define TIMED_BLOCK_PERIOD (N)
#endif
#ifndef TIMED_BLOCK_DRAWS
#define TIMED_BLOCK_DRAWS (N)
#endif
#ifndef TIMED_BLOCK_SLACK
#define TIMED_BLOCK_SLACK 1.0
#endif

#include <unordered_map>
#include <set>
#include <map>

namespace timed_block {

typedef std::bitset<N> State;
struct Edge { int i, j, t; double w; };                       // from block state i to j by operator t (-1: virtual)
struct Matrix { std::vector<Edge> edges; std::vector<double> virtual_rate; };
struct Event { double time; int t; };
struct Less { bool operator()(const State& a, const State& b) const {
	for(int i=N-1;i>=0;i--) if(a[i]!=b[i]) return b[i]; return false; } };
struct Block {
	std::vector<int> site, diag, kind;                        // kind: 0 internal, -1 unaffected, >0 class of alternatives
	std::vector<std::vector<int> > alternatives;
	std::vector<std::unordered_map<State,Matrix> > cache;
	State inside, markov; int d; size_t cached;
};

std::vector<Block> blocks;
long calls = 0, lifts = 0, lift_draws = 0, roots = 0, jumps = 0, grids = 0, phase_rejects = 0, overflows = 0;
int largest = 0, need_phase = 0, ready = 0;

inline double sgn_of(const State& product, const State& s){ return -double(2*(int((product & (~s)).count())%2)-1); }
inline double local_energy(const Block& b, const State& s){
	std::complex<double> sum = 0; for(size_t i=0;i<b.diag.size();i++) sum += sgn_of(D0_product[b.diag[i]],s) * D0_coeff[b.diag[i]];
	return sum.real();
}
inline std::complex<double> amp(int k, const State& s){ // d_k at the state reached by the operator, as in calc_d()
	std::complex<double> sum = 0; for(int i=0;i<D_size[k];i++) sum += sgn_of(D_product[k][i],s) * D_coeff[k][i];
	return sum;
}
inline int encode(const Block& b, const State& s){ int h = 0; for(size_t i=0;i<b.site.size();i++) if(s[b.site[i]]) h |= 1<<i; return h; }
inline void decode(const Block& b, int h, State& s){ for(size_t i=0;i<b.site.size();i++) s[b.site[i]] = (h>>i)&1; }
inline State twist(){ // end state of the walk relative to its start: zero for closed walks, tau for the defect ensemble
#ifdef DEFECT
	return defect_tau;
#else
	return State();
#endif
}
inline void fail(const char* msg){ std::cout << "Error in timed block update: " << msg << std::endl; exit(1); }

void setup(){
	int cap = TIMED_BLOCK_CAP; if(cap < 2) fail("TIMED_BLOCK_CAP must be at least 2");
	std::set<State,Less> seeds, menu;
	for(int k=0;k<Nop;k++){ int n = P_matrix[k].count(); if(n < 30 && (1<<n) <= cap) seeds.insert(P_matrix[k]); }
	for(std::set<State,Less>::iterator x=seeds.begin();x!=seeds.end();++x){ // maximal supports among overlapping seeds
		bool extended = false;
		for(std::set<State,Less>::iterator y=seeds.begin();y!=seeds.end();++y){
			State v = (*x) | (*y); int n = v.count();
			if(((*x) & (*y)).none() || v == *x || n >= 30 || (1<<n) > cap) continue;
			menu.insert(v); extended = true;
		}
		if(!extended) menu.insert(*x);
	}
	State covered; std::vector<State> chosen;
	for(std::set<State,Less>::iterator v=menu.begin();v!=menu.end();++v){
		bool contained = false;
		for(std::set<State,Less>::iterator y=menu.begin();y!=menu.end();++y) if(*y != *v && ((*v) & ~(*y)).none()){ contained = true; break; }
		if(!contained){ chosen.push_back(*v); covered |= *v; }
	}
	for(int i=0;i<N;i++) if(!covered[i]){ State v; v.set(i); chosen.push_back(v); } // spins no operator support reaches
	for(size_t c=0;c<chosen.size();c++){
		Block b; b.inside = chosen[c]; b.cached = 0;
		for(int i=0;i<N;i++) if(b.inside[i]) b.site.push_back(i);
		b.d = 1<<b.site.size(); largest = max(largest,b.d);
		State env;
		for(int i=0;i<D0_size;i++) if((D0_product[i] & b.inside).any()){ env |= D0_product[i]; b.diag.push_back(i); }
		std::map<State,std::vector<int>,Less> cls;
		for(int k=0;k<Nop;k++) cls[P_matrix[k] & ~b.inside].push_back(k);
		b.alternatives.push_back(cls[State()]);
		b.kind.assign(Nop,0);
		for(std::map<State,std::vector<int>,Less>::iterator it=cls.begin();it!=cls.end();++it){
			bool relevant = it->second.size() > 1;
			for(size_t a=0;a<it->second.size();a++){ int k = it->second[a];
				if((P_matrix[k] & b.inside).any()) relevant = true;
				for(int i=0;i<D_size[k];i++) if((D_product[k][i] & b.inside).any()) relevant = true;
			}
			int kind = it->first.none() ? 0 : (relevant ? int(b.alternatives.size()) : -1);
			if(kind > 0) b.alternatives.push_back(it->second);
			for(size_t a=0;a<it->second.size();a++){ int k = it->second[a]; b.kind[k] = kind;
				if(kind >= 0) for(int i=0;i<D_size[k];i++) env |= D_product[k][i];
			}
		}
		b.markov = env & ~b.inside; b.cache.resize(b.alternatives.size());
		blocks.push_back(b);
	}
#ifndef ABS_WEIGHTS
	for(int k=0;k<Nop;k++) for(int i=0;i<D_size[k];i++) if(std::complex<double>(D_coeff[k][i]).imag() != 0) need_phase = 1;
#endif
	ready = 1;
}

const Matrix* matrix(Block& b, const State& outside, int kind){
	State key = outside & b.markov;
	std::unordered_map<State,Matrix>::iterator it = b.cache[kind].find(key);
	if(it != b.cache[kind].end()) return &it->second;
	Matrix M; State s = outside, y;
	for(int h=0;h<b.d;h++){
		decode(b,h,s);
		if(!kind) M.virtual_rate.push_back(local_energy(b,s));
		for(size_t a=0;a<b.alternatives[kind].size();a++){ int t = b.alternatives[kind][a];
			y = s ^ P_matrix[t]; double w = std::abs(amp(t,y));
			if(w == 0.0) continue;
			Edge e = {h,encode(b,y),t,w}; M.edges.push_back(e);
		}
	}
	if(!kind){
		double hi = *std::max_element(M.virtual_rate.begin(),M.virtual_rate.end());
		for(int h=0;h<b.d;h++){ double w = M.virtual_rate[h] = (hi-M.virtual_rate[h]) + TIMED_BLOCK_SLACK; Edge e = {h,h,-1,w}; M.edges.push_back(e); }
	}
	b.cached++;
	return &b.cache[kind].insert(std::make_pair(key,M)).first->second;
}

// Independent exponentials conditioned on their sum; the slowest one is the pivot and all rates share one tilt.
void lift(std::vector<Event>& path){
	path.clear(); if(!q) return;
	int h = std::min_element(Energies,Energies+q+1) - Energies;
	static std::vector<double> rate, dt; rate.resize(q+1); dt.resize(q+1);
	double lo = 0, hi = (q+1.)/beta;
	for(int k=0;k<48;k++){
		double a = (lo+hi)*.5, mean = 0;
		for(int i=0;i<=q;i++) mean += 1/((Energies[i]-Energies[h])+a);
		if(mean > beta) lo = a; else hi = a;
	}
	for(int i=0;i<=q;i++) rate[i] = (Energies[i]-Energies[h]) + hi;
	std::exponential_distribution<double> ex(1);
	for(;;){
		lift_draws++; double left = beta;
		for(int i=0;i<=q && left>0;i++) if(i!=h) left -= dt[i] = ex(rng)/rate[i];
		if(left > 0 && ex(rng) >= rate[h]*left){ dt[h] = left; break; }
	}
	double t = 0;
	for(int i=0;i<q;i++){ Event e = {t += dt[i],Sq[i]}; path.push_back(e); }
}

inline void normalize(double* f, int n){
	double mx = *std::max_element(f,f+n);
	if(!(mx > 0) || !std::isfinite(mx)) fail("transfer product out of range");
	double inv = 1/mx; for(int i=0;i<n;i++) f[i] *= inv;
}
inline int draw(const std::vector<double>& w){
	double total = 0; for(size_t i=0;i<w.size();i++) total += w[i];
	if(!(total > 0) || !std::isfinite(total)) fail("conditional out of range");
	double x = total*val(rng); int last = -1;
	for(size_t i=0;i<w.size();i++) if(w[i] > 0){ if(x < w[i]) return i; x -= w[i]; last = i; }
	return last;
}

void redraw(Block& b, State& root, std::vector<Event>& path){
	calls++;
	if(b.cached > 256){ for(size_t i=0;i<b.cache.size();i++) b.cache[i].clear(); b.cached = 0; } // pointers live for one call
	static std::vector<Event> keep, newly; static std::vector<const Matrix*> mat; static std::vector<double> time, f, g, w, table;
	static std::vector<const Edge*> choices;
	keep.clear(); newly.clear(); mat.clear(); time.clear();
	State s = root; double prev = 0;
	std::exponential_distribution<double> ex(1);
	const Matrix* A = matrix(b,s,0);
	for(size_t j=0;j<=path.size();j++){
		double end = j==path.size() ? double(beta) : path[j].time;
		double rate = A->virtual_rate[encode(b,s)];
		if(!(rate > 0) || !std::isfinite(rate)) fail("invalid virtual rate");
		for(double t=prev;;){
			double next = t + ex(rng)/rate;
			if(next >= end) break;
			if(!(next > t)) fail("virtual event below time resolution");
			t = next; mat.push_back(A); time.push_back(t);
		}
		if(j == path.size()) break;
		int t = path[j].t, kind = b.kind[t];
		if(kind < 0) keep.push_back(path[j]);
		else{ mat.push_back(kind ? matrix(b,s,kind) : A); time.push_back(end); }
		s ^= P_matrix[t];
		if(kind) A = matrix(b,s,0);
		prev = end;
	}
	if(s != (root ^ twist())) fail("walk does not end where it should");
	int d = b.d; grids += mat.size();
	f.assign(d*d,0.0); g.assign(d*d,0.0);
	for(int j=0;j<d;j++) f[j*d+j] = 1;
	for(size_t k=0;k<mat.size();k++){ // product over the grid; rows are current states, columns are root states
		std::fill(g.begin(),g.end(),0.0);
		const std::vector<Edge>& E = mat[k]->edges;
		for(size_t a=0;a<E.size();a++){ double* out = &g[E[a].j*d]; const double* in = &f[E[a].i*d]; for(int j=0;j<d;j++) out[j] += in[j]*E[a].w; }
		normalize(&g[0],d*d); f.swap(g);
	}
	int tw = encode(b,twist());
	w.resize(d);
    for(int j=0;j<d;j++){
        w[j] = f[(j^tw)*d+j];
#ifdef NO_SPIN_FLIP
        // Condition on the magnetization of the current sector, including
        // the exterior. The twist alone only fixes the endpoint.
        State trial = root;
        decode(b,j,trial);
        if(trial.count()!=root.count()) w[j]=0;
#endif
    }
	int h = draw(w), x = h^tw;
	table.assign((mat.size()+1)*d,0.0); table[h] = 1;
	for(size_t k=0;k<mat.size();k++){
		double* row = &table[k*d];
		const std::vector<Edge>& E = mat[k]->edges;
		for(size_t a=0;a<E.size();a++) row[d+E[a].j] += row[E[a].i]*E[a].w;
		normalize(row+d,d);
	}
	for(size_t k=mat.size();k--;){
		choices.clear(); w.clear();
		const std::vector<Edge>& E = mat[k]->edges;
		for(size_t a=0;a<E.size();a++) if(E[a].j == x){ choices.push_back(&E[a]); w.push_back(table[k*d+E[a].i]*E[a].w); }
		const Edge* e = choices[draw(w)];
		if(e->t >= 0){ Event ev = {time[k],e->t}; newly.push_back(ev); }
		x = e->i;
	}
	if(x != h) fail("traceback failed");
	roots += h != encode(b,root);
	decode(b,h,root);
	int delta = int(keep.size()+newly.size()) - int(path.size()); jumps += delta<0 ? -delta : delta;
	path.clear();
	std::merge(keep.begin(),keep.end(),newly.rbegin(),newly.rend(),std::back_inserter(path),
		[](const Event& a, const Event& c){ return a.time < c.time; });
}

std::complex<double> product(const State& root, const std::vector<Event>& path){
	std::complex<double> D = 1; State s = root;
	for(size_t j=0;j<path.size();j++){ s ^= P_matrix[path[j].t]; D *= amp(path[j].t,s); }
	return D;
}

} // namespace timed_block

void timed_block_update(){ // one lift, TIMED_BLOCK_DRAWS block draws, then back to the PMR configuration
    // The timed kernel reserves two slots. Apply the same support
    // restriction to its input when other kernels can fill those slots.
    if(q+2>=qmax){ qmax_achieved=1; return; }
	using namespace timed_block;
	if(!ready) setup();
	if(blocks.empty()) return;
	static std::vector<Event> path, backup;
	GetEnergies(); lift(path); lifts++;
	State root = lattice, root_backup; std::complex<double> D = need_phase ? product(root,path) : 1.0;
	for(int n=0;n<TIMED_BLOCK_DRAWS;n++){
		backup = path; root_backup = root;
		redraw(blocks[int(val(rng)*blocks.size())%blocks.size()],root,path);
		bool keep_old = false;
		if(int(path.size())+2 >= qmax){ qmax_achieved = 1; overflows++; keep_old = true; }
		else if(need_phase){
			std::complex<double> Dn = product(root,path);
			double r = std::abs(Dn.real())*std::abs(D) / (std::abs(Dn)*std::abs(D.real()));
			if(val(rng) < r) D = Dn; else{ keep_old = true; phase_rejects++; }
		}
		if(keep_old){ path.swap(backup); root = root_backup; }
	}
	lattice = root; z = lattice; q = path.size();
	for(int i=0;i<q;i++) Sq[i] = path[i].t;
	currWeight = GetWeight();
	if(REALW(currD) == 0) fail("installed walk has zero weight");
}

void timed_block_report(){
	using namespace timed_block;
	std::cout << "Timed block update: blocks = " << blocks.size() << ", largest dimension = " << largest << ", lifts = " << lifts
		<< ", lift draws = " << lift_draws << ", block draws = " << calls << ", root changes = " << roots << ", grid points = " << grids
		<< ", phase rejections = " << phase_rejects << ", qmax rejections = " << overflows << std::endl;
}
