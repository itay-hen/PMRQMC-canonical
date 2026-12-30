//
// Spin-flip cluster heat bath for closed PMR walks (opt-in, compile with -DFLIP_CLUSTER).
//
// The closed walk is lifted to event times (timed_block.hpp). An operator that flips one spin and whose D
// terms act on that spin only has a modulus g that does not depend on the state; it is a cut operator. On
// every spin with a cut operator, virtual events are added at rate g. Cut operators and virtual events
// divide the time circle of the spin into segments, and each cut weighs g whether or not the spin changes
// across it. The diagonal terms bond the segments as in the Swendsen-Wang construction (fields enter as
// flip odds; a product of three or more Z is split into a flat part and a rigid part), every other operator
// joins the spins it flips or reads, and each cluster is flipped with its heat-bath probability. Cuts whose
// two sides then differ are cut operators; the others are removed. The times are discarded afterwards. The
// construction follows flip_cluster.hpp of itay-hen/upmr-qmc. As in timed_block.hpp, when the code samples
// |Re(prod d_k)| and some coefficient is complex, each draw is accepted with the ratio of |cos(phase)|.
//
// Options: FLIP_CLUSTER_PERIOD (ordinary updates between calls, default N), FLIP_CLUSTER_DRAWS (cluster draws
// per call, default 1), FLIP_CLUSTER_ONLY (no ordinary updates; ergodic only if every operator is a cut operator).
//

#ifdef DEFECT
#error "FLIP_CLUSTER is implemented for closed walks only"
#endif
#ifndef FLIP_CLUSTER_PERIOD
#define FLIP_CLUSTER_PERIOD (N)
#endif
#ifndef FLIP_CLUSTER_DRAWS
#define FLIP_CLUSTER_DRAWS 1
#endif

namespace flip_cluster {

using timed_block::State; using timed_block::Event; using timed_block::sgn_of; using timed_block::amp;

struct Bonds { // union-find over segments with accumulated log odds
	std::vector<int> parent, rank; std::vector<double> odds;
	int add(){ int i = parent.size(); parent.push_back(i); rank.push_back(0); odds.push_back(0); return i; }
	int find(int i){ while(parent[i] != i){ parent[i] = parent[parent[i]]; i = parent[i]; } return i; }
	void join(int i, int j){ i = find(i); j = find(j); if(i == j) return;
		if(rank[i] < rank[j]) std::swap(i,j);
		parent[j] = i; odds[i] += odds[j]; if(rank[i] == rank[j]) rank[i]++; }
	void bias(int i, double x){ odds[find(i)] += x; }
};
struct Item { double time; int t, c; };            // t < 0: virtual event on spin c
struct Cut { int item, c, before, after, ob, oa; };

std::vector<int> cutop, cutof;                      // spin -> cut operator, operator -> spin
std::vector<double> g;
std::vector<std::vector<int> > touch, incident, support;
long calls = 0, lifts = 0, clusters = 0, virtuals = 0, changed = 0, phase_rejects = 0, overflows = 0;
double largest = 0, flipped = 0;
int ready = 0, pinned = 0, need_phase = 0;

inline void fail(const char* msg){ std::cout << "Error in flip cluster update: " << msg << std::endl; exit(1); }

void setup(){
	cutop.assign(N,-1); cutof.assign(Nop,-1); g.assign(N,0.0); touch.resize(Nop); incident.resize(N); support.resize(D0_size);
	bool any = false;
	for(int k=0;k<Nop;k++){
		State all = P_matrix[k]; for(int i=0;i<D_size[k];i++) all |= D_product[k][i];
		if(P_matrix[k].count() == 1 && all == P_matrix[k]){
			int c = 0; while(!P_matrix[k][c]) c++;
			State s; double w0 = std::abs(amp(k,s)); s.set(c); double w1 = std::abs(amp(k,s));
			if(w0 > 0 && std::fabs(w0-w1) <= 1e-12*w0 && cutop[c] < 0){ cutop[c] = k; cutof[k] = c; g[c] = w0; any = true; continue; }
		}
		pinned = 1;
		for(int i=0;i<N;i++) if(all[i]) touch[k].push_back(i);
	}
	if(!any) fail("no single-spin operator of constant modulus");
	for(int j=0;j<D0_size;j++) for(int i=0;i<N;i++) if(D0_product[j][i]){ support[j].push_back(i); incident[i].push_back(j); }
#ifndef ABS_WEIGHTS
	for(int k=0;k<Nop;k++) for(int i=0;i<D_size[k];i++) if(std::complex<double>(D_coeff[k][i]).imag() != 0) need_phase = 1;
#endif
	ready = 1;
}

void draw(State& root, std::vector<Event>& path){
	calls++;
	static std::vector<Item> items, fresh; static std::vector<Cut> cuts; static std::vector<Event> next;
	std::exponential_distribution<double> gap(1);
	for(;;){ // virtual events; their times must differ from all event times
		fresh.clear();
		for(int i=0;i<N;i++) if(cutop[i] >= 0) for(double t=gap(rng)/g[i];t<beta;t+=gap(rng)/g[i]){ Item it = {t,-1,i}; fresh.push_back(it); }
		std::sort(fresh.begin(),fresh.end(),[](const Item& a, const Item& b){ return a.time < b.time; });
		items.clear(); size_t k = 0;
		for(size_t j=0;j<path.size();j++){
			while(k < fresh.size() && fresh[k].time < path[j].time) items.push_back(fresh[k++]);
			Item it = {path[j].time,path[j].t,-1}; items.push_back(it);
		}
		while(k < fresh.size()) items.push_back(fresh[k++]);
		bool tie = false;
		for(size_t j=1;j<items.size();j++) if(!(items[j].time > items[j-1].time) && (items[j].t < 0 || items[j-1].t < 0)) tie = true;
		if(!tie) break;
	}
	virtuals += fresh.size();
	Bonds b; State s = root; std::vector<int> leg(N), first; std::vector<double> start(N,0.0), length, last(D0_size,0.0);
	for(int i=0;i<N;i++){ leg[i] = b.add(); length.push_back(0); }
	first = leg; cuts.clear();
	auto interval = [&](int j, double time){
		double dt = time - last[j]; if(dt <= 0) return; last[j] = time;
		const std::vector<int>& v = support[j]; int k = v.size(); if(!k) return;
		double w = 2*std::real(sgn_of(D0_product[j],s)*D0_coeff[j])*dt;   // log weight of flipping an odd number of its spins
		if(k == 1){ b.bias(leg[v[0]],w); return; }
		if(!(w < 0) || !(val(rng) < -std::expm1(w))) return;             // flat part: the term imposes nothing here
		for(int i=1;i<k;i++) b.join(leg[v[0]],leg[v[i]]);
		if(k & 1) b.bias(leg[v[0]],-INFINITY);                           // an odd product forbids the joint flip
	};
	auto cut = [&](int item, int i, double time, bool hop){
		for(size_t a=0;a<incident[i].size();a++) interval(incident[i][a],time);
		length[leg[i]] += time - start[i]; start[i] = time;
		int v = b.add(); length.push_back(0);
		Cut c = {item,i,leg[i],v,int(s[i]),int(s[i])^int(hop)}; cuts.push_back(c);
		if(hop) s.flip(i);
		leg[i] = v;
	};
	for(int j=0;j<int(items.size());j++){
		const Item& it = items[j];
		if(it.t < 0){ cut(j,it.c,it.time,false); continue; }
		if(cutof[it.t] >= 0){ cut(j,cutof[it.t],it.time,true); continue; }
		int t = it.t; const std::vector<int>& v = touch[t];
		for(int i=0;i<N;i++) if(P_matrix[t][i]) for(size_t a=0;a<incident[i].size();a++) interval(incident[i][a],it.time);
		State y = s ^ P_matrix[t], yf = y;                               // d_k is evaluated at the state reached
		double cur = std::abs(amp(t,y)); if(!(cur > 0)) fail("invalid input walk");
		for(size_t a=0;a<v.size();a++){ yf.flip(v[a]); b.join(leg[v[0]],leg[v[a]]); }
		double alt = std::abs(amp(t,yf));
		b.bias(leg[v[0]],alt == 0.0 ? -INFINITY : std::log(alt)-std::log(cur));
		s = y;
	}
	if(s != root) fail("walk is not closed");
	for(int j=0;j<D0_size;j++) interval(j,beta);
	for(int i=0;i<N;i++){ length[leg[i]] += beta - start[i]; b.join(first[i],leg[i]); }
	int size = b.parent.size(); std::vector<int> flip(size,0); std::vector<double> mass(size,0.0);
	for(int i=0;i<size;i++) mass[b.find(i)] += length[i];
	double big = 0, moved = 0, total = N*double(beta);
	for(int i=0;i<size;i++) if(b.find(i) == i){
		clusters++; double x = b.odds[i]; if(std::isnan(x)) fail("odds out of range");
		flip[i] = val(rng) < (x >= 0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x)));
		big = max(big,mass[i]); if(flip[i]) moved += mass[i];
	}
	largest += big/total; flipped += moved/total; changed += moved > 0;
	for(int i=0;i<N;i++) if(flip[b.find(first[i])]) root.flip(i);
	next.clear(); size_t c = 0;
	for(int j=0;j<int(items.size());j++){
		if(c < cuts.size() && cuts[c].item == j){
			const Cut& x = cuts[c++];
			if((x.ob^flip[b.find(x.before)]) != (x.oa^flip[b.find(x.after)])){ Event e = {items[j].time,cutop[x.c]}; next.push_back(e); }
		} else { Event e = {items[j].time,items[j].t}; next.push_back(e); }
	}
	path.swap(next);
}

} // namespace flip_cluster

void flip_cluster_update(){ // one lift, FLIP_CLUSTER_DRAWS cluster draws, then back to the PMR configuration
	using namespace flip_cluster;
	if(!ready) setup();
	static std::vector<Event> path, backup;
	GetEnergies(); timed_block::lift(path); lifts++;
	State root = lattice, root_backup; std::complex<double> D = need_phase ? timed_block::product(root,path) : 1.0;
	for(int n=0;n<FLIP_CLUSTER_DRAWS;n++){
		backup = path; root_backup = root;
		draw(root,path);
		bool keep_old = false;
		if(int(path.size())+2 >= qmax){ qmax_achieved = 1; overflows++; keep_old = true; }
		else if(need_phase){
			std::complex<double> Dn = timed_block::product(root,path);
			double r = std::abs(Dn.real())*std::abs(D) / (std::abs(Dn)*std::abs(D.real()));
			if(val(rng) < r) D = Dn; else{ keep_old = true; phase_rejects++; }
		}
		if(keep_old){ path.swap(backup); root = root_backup; }
	}
	lattice = root; z = lattice; q = path.size();
	for(int i=0;i<q;i++) Sq[i] = path[i].t;
	currWeight = GetWeight();
	if(REALW(currD) == 0) flip_cluster::fail("installed walk has zero weight");
}

void flip_cluster_report(){
	using namespace flip_cluster;
	double d = calls ? double(calls) : 1.0;
	std::cout << "Flip cluster update: lifts = " << lifts << ", draws = " << calls << ", clusters per draw = " << clusters/d
		<< ", largest cluster = " << largest/d << ", virtual events per draw = " << virtuals/d << ", flipped fraction = " << flipped/d
		<< ", changed = " << changed << ", phase rejections = " << phase_rejects << ", qmax rejections = " << overflows
		<< (pinned ? " (pinned operators present)" : "") << std::endl;
}
