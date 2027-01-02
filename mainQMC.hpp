#ifdef PMR_V37
#include "spin_half.hpp"
#endif
//
// This program implements Permutation Matrix Representation Quantum Monte Carlo for arbitrary spin-1/2 Hamiltonians.
//
// This program is introduced in the paper:
// Lev Barash, Arman Babakhani, Itay Hen, A quantum Monte Carlo algorithm for arbitrary spin-1/2 Hamiltonians, Physical Review Research 6, 013281 (2024).
//
// This program is licensed under a Creative Commons Attribution 4.0 International License:
// http://creativecommons.org/licenses/by/4.0/
//
// ExExFloat datatype and calculation of divided differences are described in the paper:
// L. Gupta, L. Barash, I. Hen, Calculating the divided differences of the exponential function by addition and removal of inputs, Computer Physics Communications 254, 107385 (2020)
//

#include<iostream>
#include<fstream>
#include<iomanip>
#include<complex>
#include<random>
#include<cstdlib>
#include<algorithm>
#include<csignal>
#include<bitset>
#include<vector>
#include<sstream>
#include<string>
#include"divdiff.hpp"
// Transpose sparse cycle membership using only the public bitset API.
// An OR over a tile tells us which operators occur anywhere in it.
// Keep the original bit positions, even for duplicate or empty cycles.
template<std::size_t Width, std::size_t Height>
inline void pmr_index_cycles(const std::bitset<Width>* source,
                             std::bitset<Height>* dest) {
#ifndef PMR_DENSE_CYCLE_INDEX
    if (Width >= 256 && Height >= 32) {
        for (std::size_t first = 0; first < Height; first += 64) {
            const auto end = first + std::min<std::size_t>(64, Height - first);
            std::bitset<Width> active;
            for (auto j = first; j < end; ++j) active |= source[j];
            for (std::size_t i = 0; i < Width; ++i) {
                if (!active[i]) continue;
                for (auto j = first; j < end; ++j)
                    if (source[j][i]) dest[i].set(j);
            }
        }
        return;
    }
#endif
    for (std::size_t i = 0; i < Width; ++i)
        for (std::size_t j = 0; j < Height; ++j)
            if (source[j].test(i)) dest[i].set(j);
}

#include"hamiltonian.hpp" // use a header file, which defines the Hamiltonian and the custom observables
#include"parameters.hpp"  // parameters of the simulation such as the number of Monte-Carlo updates

#define measurements (steps/stepsPerMeasurement)

#ifdef EXHAUSTIVE_CYCLE_SEARCH
	#define rmin 0                            // length r of sub-sequence is chosen randomly between rmin and rmax
	#define rmax cycle_max_len
	#define lmin r                            // cycle lengths must be between lmin and lmax
	#define lmax cycle_max_len
#else
	#define rmin (cycle_min_len-1)/2
	#define rmax (cycle_max_len+1)/2
	#define lmin 2*r-1
	#define lmax 2*r+1
#endif

static std::random_device rd;
static std::mt19937 rng;
static std::uniform_int_distribution<> dice2(0,1);
static std::uniform_int_distribution<> diceN(0,N-1);
static std::uniform_int_distribution<> diceNop(0,Nop-1);
static std::uniform_real_distribution<> val(0.0,1.0);
static std::geometric_distribution<> geometric_int(GAPS_GEOMETRIC_PARAMETER);

ExExFloat beta_pow_factorial[qmax]; // contains the values (-beta)^q / q!
double factorial[qmax]; // contains the values q!
int cycle_len[Ncycles];
int cycles_used[Ncycles];
int cycles_used_backup[Ncycles];
int cycle_min_len, cycle_max_len, found_cycles, min_index, max_index;

#ifndef MEASURE_CUSTOM_OBSERVABLES
#define Nobservables 0
#endif

const int N_all_observables = Nobservables + 8;
int valid_observable[N_all_observables];

unsigned long long bin_length = measurements / Nbins, bin_length_old;
double in_bin_sum[N_all_observables];
double bin_mean[N_all_observables][Nbins];
double in_bin_sum_sgn;
double bin_mean_sgn[Nbins];
double in_bin_sum_q = 0, bin_mean_q[Nbins];   // per-bin mean of q (diagnostics)
#ifdef MEASURE_CUSTOM_OBSERVABLES
unsigned long long obs_fired[Nobservables]; // number of measurements at which an off-diagonal term of observable n fired
#endif
double in_bin_sum_m2 = 0, bin_mean_m2[Nbins]; // per-bin mean of (Sz-magnetization per site)^2

int q;
int q_saved;
int qmax_achieved=0;

divdiff *d, *dfs, *ds1, *ds2;

std::bitset<N> lattice;
std::bitset<N> lattice_backup;
std::bitset<N> z;
std::bitset<Nop> P;
std::bitset<Ncycles> P_in_cycles[Nop];

int Sq[qmax];	// list of q operator indices
int Sq_backup[qmax];
int Sq_saved[qmax];
int Sq_subseq[qmax];
int Sq_gaps[qmax];
double Energies[qmax+1];
double Energies_backup[qmax+1];
int eoccupied[qmax+1];
double currEnergy;
std::complex<double> old_currD, currD;
std::complex<double> currD_partial[qmax];

#ifdef ABS_WEIGHTS
#define REALW    std::abs
#else
#define REALW    std::real
#endif

int distance_from_identity = 0;
int saved_distance_from_identity;

ExExFloat zero, currWeight; int TstepsFinished = 0;
unsigned long long step = 0;
unsigned long long measurement_step = 0;

unsigned int rng_seed;
double meanq = 0;
double maxq = 0;
double start_time;
int save_data_flag = 0, mpi_rank = 0, mpi_size = 0, resume_calc = 0;

#define fout(obj) { foutput.write((char *)& obj, sizeof(obj)); }
#define fin(obj)  { finput.read((char *)& obj, sizeof(obj)); }

#ifdef DEFECT
void stage_save();
#endif
void save_QMC_data(int printout = 1){
	if(printout) std::cout<<"SIGTERM signal detected. Saving unfinished calculation...";
	char fname[100]; if(mpi_size>0) sprintf(fname,"qmc_data_%d.dat",mpi_rank); else sprintf(fname,"qmc_data.dat");
	std::ofstream foutput(fname,std::ios::binary); double elapsed;
	fout(rng); fout(bin_length);
	fout(cycle_len); fout(cycles_used); fout(cycles_used_backup); fout(cycle_min_len); fout(cycle_max_len);
	fout(found_cycles); fout(min_index); fout(max_index); fout(TstepsFinished);
	fout(in_bin_sum); fout(bin_mean); fout(in_bin_sum_sgn); fout(bin_mean_sgn); 
	fout(q); fout(qmax_achieved); fout(lattice); fout(z); fout(P); fout(P_in_cycles);
	fout(Sq); fout(Sq_backup); fout(Sq_subseq); fout(Sq_gaps);
	fout(Energies); fout(Energies_backup); fout(eoccupied); fout(currEnergy); fout(valid_observable);
	fout(currD); fout(old_currD); fout(currD_partial); fout(zero); fout(currWeight); fout(step); fout(measurement_step); 
	fout(rng_seed); fout(meanq); fout(maxq);
#ifdef MEASURE_CUSTOM_OBSERVABLES
	fout(obs_fired);
#endif
	fout(bin_mean_q); fout(bin_mean_m2); fout(in_bin_sum_q); fout(in_bin_sum_m2);
#ifdef MPI_VERSION
	elapsed = MPI_Wtime() - start_time;
#else
	elapsed = (double)clock() / CLOCKS_PER_SEC - start_time;
#endif
	fout(elapsed);
	foutput.close();
	if(!foutput){
		std::cerr << "Error writing " << fname << std::endl;
#ifdef MPI_VERSION
		MPI_Abort(MPI_COMM_WORLD,1);
#else
		exit(1);
#endif
	}
#ifdef DEFECT
	stage_save();
#endif
	if(printout) std::cout<<"done"<<std::endl; fflush(stdout);
}

int check_QMC_data(){
#ifdef RESUME_CALCULATION
	int i,r,g; char fname[100];
	if(mpi_rank==0 && mpi_size>0){
		r = 1;
		for(i=0;i<mpi_size;i++){
			sprintf(fname,"qmc_data_%d.dat",i);
			std::ifstream finput(fname,std::ios::binary);
			g = finput.good(); if(g) finput.close(); r = r && g;
		}
	} else{
		if(mpi_size>0) sprintf(fname,"qmc_data_%d.dat",mpi_rank); else sprintf(fname,"qmc_data.dat");
		std::ifstream finput(fname,std::ios::binary);
		r = finput.good(); if(r) finput.close();
	}
#else
	int r = 0;
#endif
	return r;
}

void load_QMC_data(){
	char fname[100]; if(mpi_size>0) sprintf(fname,"qmc_data_%d.dat",mpi_rank); else sprintf(fname,"qmc_data.dat");
	std::ifstream finput(fname,std::ios::binary); double elapsed;
	if(finput.good()){
		fin(rng); fin(bin_length_old);
		fin(cycle_len); fin(cycles_used); fin(cycles_used_backup); fin(cycle_min_len); fin(cycle_max_len);
		fin(found_cycles); fin(min_index); fin(max_index); fin(TstepsFinished);
		fin(in_bin_sum); fin(bin_mean); fin(in_bin_sum_sgn); fin(bin_mean_sgn); 
		fin(q); fin(qmax_achieved); fin(lattice); fin(z); fin(P); fin(P_in_cycles);
		fin(Sq); fin(Sq_backup); fin(Sq_subseq); fin(Sq_gaps);
		fin(Energies); fin(Energies_backup); fin(eoccupied); fin(currEnergy); fin(valid_observable);
		fin(currD); fin(old_currD); fin(currD_partial); fin(zero); fin(currWeight); fin(step); fin(measurement_step); 
		fin(rng_seed); fin(meanq); fin(maxq);
#ifdef MEASURE_CUSTOM_OBSERVABLES
		fin(obs_fired);
#endif
		fin(bin_mean_q); fin(bin_mean_m2); fin(in_bin_sum_q); fin(in_bin_sum_m2);
		fin(elapsed); if(finput.gcount()==0) elapsed = 0;
		finput.close(); start_time -= elapsed;
		if(mpi_size > 0){
			if(TstepsFinished){
				std::cout<<"MPI process No. "<< mpi_rank <<" loaded unfinished calculation: all Tsteps completed, main steps completed: "
				    <<measurement_step*stepsPerMeasurement<<" of "<<steps<<"."<<std::endl;
			} else std::cout <<"MPI process No. "<< mpi_rank <<" loaded unfinished calculation: Tsteps completed: "<<step<<" of "<<Tsteps<<"."<<std::endl;
		} else{
			if(TstepsFinished){
				std::cout<<"Loaded unfinished calculation: all Tsteps completed, main steps completed: "
				    <<measurement_step*stepsPerMeasurement<<" of "<<steps<<"."<<std::endl;
			} else std::cout <<"Loaded unfinished calculation: Tsteps completed: "<<step<<" of "<<Tsteps<<"."<<std::endl;
		}
	} else{
		if(mpi_size>0) std::cout<<"MPI process No. "<<mpi_rank<<": error opening file "<<fname<<std::endl;
		else std::cout<<"Error opening file "<<fname<<std::endl; fflush(stdout);
#ifdef MPI_VERSION
		MPI_Abort(MPI_COMM_WORLD,1);
#else
		exit(1);
#endif
	}
	if(bin_length != bin_length_old){ // It is allowed to increase steps by an integer number of times for a completed calculation
		if(bin_length > 0 && bin_length % bin_length_old == 0){ // All other parameters should remain unchanged
			double sum; int i, j, o, m = bin_length / bin_length_old, curr_bins = Nbins/m; // merging bins together
			for(o=0;o<N_all_observables;o++) for(i=0;i<curr_bins;i++){
				sum = 0; for(j=0;j<m;j++) sum += bin_mean[o][m*i+j]; sum /= m;
				bin_mean[o][i] = sum;
			}
			for(i=0;i<curr_bins;i++){
				sum = 0; for(j=0;j<m;j++) sum += bin_mean_sgn[m*i+j]; sum /= m;
				bin_mean_sgn[i] = sum;
			}
			for(o=0;o<N_all_observables;o++){
				sum = 0; for(i=curr_bins*m;i<Nbins;i++) sum += bin_mean[o][i]*bin_length_old;
				in_bin_sum[o] += sum;
			}
			sum = 0; for(i=curr_bins*m;i<Nbins;i++) sum += bin_mean_sgn[i]*bin_length_old;
			in_bin_sum_sgn += sum;
		} else{
			std::cout << "Error: bin_length = " << bin_length <<" is not divisible by bin_length_old = " << bin_length_old << std::endl; fflush(stdout);
#ifdef MPI_VERSION
			MPI_Abort(MPI_COMM_WORLD,1);
#else
			exit(1);
#endif
		}
	}
}

void write_config(const char* fname){ // basis state and operator sequence, for annealing between temperatures
	std::ofstream f(fname); f << lattice.to_string() << " " << q; for(int i=0;i<q;i++) f << " " << Sq[i]; f << std::endl;
}


int read_config(const char* fname, int repeat = 1){ // returns 1 if a configuration was read; repeat > 1 concatenates the sequence
	std::ifstream f(fname); if(!f.good()) return 0;
	std::string bits; int qq; f >> bits >> qq; if(!f.good() || (int)bits.size() != N || qq*repeat >= qmax) return 0;
	lattice = std::bitset<N>(bits); z = lattice;
	for(int i=0;i<qq;i++) f >> Sq[i];
	for(int r=1;r<repeat;r++) for(int i=0;i<qq;i++) Sq[r*qq+i] = Sq[i];
	q = qq*repeat; return 1;
}

#ifdef DEFECT
// Defect ensemble Z_tau = sum_y <P_tau y| e^{-beta H} |y>: walks from y = lattice to P_tau y (Section 5 of the note).
// defect.txt: line 1 = a word (operator indices) whose product is P_tau; further lines "name zmask phase"
// (zmask: char k = qubit k, '1' where the target string has Y or Z) for the diagonal factors measured here.
std::bitset<N> defect_tau; std::vector<int> defect_word;
struct DTarget{ std::string name; std::bitset<N> zm; double phase; };
std::vector<DTarget> dtargets;
double st_in_sgn = 0, st_in_q = 0, st_in_X[Nop], st_in_X2[Nop], st_in_hit[Nop], st_in_A[Nop], st_in_Xp[Nop], st_rot_maxerr = 0;
divdiff* drot;
std::vector<double> st_in_T;
std::vector<std::vector<double>> st_rows;
void defect_read(){
	std::ifstream f("defect.txt"); if(!f.good()){ std::cout << "Error: defect.txt not found" << std::endl; exit(1); }
	std::string line; std::getline(f,line); std::istringstream is(line); int k;
	defect_tau = 0; while(is >> k){ defect_word.push_back(k); defect_tau ^= P_matrix[k]; }
	std::string nm, zs; double ph;
	while(f >> nm >> zs >> ph){ DTarget t; t.name = nm; t.zm = 0; for(int i=0;i<N && i<(int)zs.size();i++) if(zs[i]=='1') t.zm.set(i); t.phase = ph; dtargets.push_back(t); }
	st_in_T.assign(dtargets.size(),0); for(k=0;k<Nop;k++) st_in_X[k] = st_in_X2[k] = st_in_hit[k] = st_in_A[k] = st_in_Xp[k] = 0;
	std::cout << "Defect ensemble: |tau| = " << defect_tau.count() << ", word length " << defect_word.size() << ", " << dtargets.size() << " diagonal targets" << std::endl;
}
std::string stage_ckpt_name(){ // per-rank file under MPI, like qmc_data_<rank>.dat; serial runs keep stage_ckpt.txt
	return mpi_size > 0 ? "stage_ckpt_" + std::to_string(mpi_rank) + ".txt" : std::string("stage_ckpt.txt"); }
void stage_save(){ // text checkpoint of the stage accumulators (completed bins and the current partial bin)
	std::ofstream f(stage_ckpt_name()); f << std::setprecision(17);
	f << st_in_sgn << " " << st_in_q;
	for(int k=0;k<Nop;k++) f << " " << st_in_X[k] << " " << st_in_X2[k] << " " << st_in_hit[k] << " " << st_in_A[k] << " " << st_in_Xp[k];
	for(double v : st_in_T) f << " " << v;
	f << "\n" << st_rows.size() << "\n";
	for(auto& r : st_rows){ f << r.size(); for(double v : r) f << " " << v; f << "\n"; }
}
void stage_load(){
	std::ifstream f(stage_ckpt_name()); if(!f.good()){ std::cout << "Error: " << stage_ckpt_name() << " missing" << std::endl; exit(1); }
	f >> st_in_sgn >> st_in_q;
	for(int k=0;k<Nop;k++) f >> st_in_X[k] >> st_in_X2[k] >> st_in_hit[k] >> st_in_A[k] >> st_in_Xp[k];
	for(auto& v : st_in_T) f >> v;
	size_t n, m; f >> n; st_rows.assign(n, std::vector<double>());
	for(size_t i=0;i<n;i++){ f >> m; st_rows[i].resize(m); for(size_t j=0;j<m;j++) f >> st_rows[i][j]; }
	std::cout << "Stage accumulators restored: " << n << " completed bins" << std::endl;
}
#endif

double CalcEnergy(){ // calculate the energy <z | D_0 | z> of a given configuration of spins
	std::complex<double> sum = 0;
	for(int i=0;i<D0_size;i++) sum -= double(2*(int((D0_product[i] & (~lattice)).count())%2)-1) * D0_coeff[i];
	return sum.real();
}

std::complex<double> calc_d(int k){ // calculate d_k = <z | D_k | z> for the current configuration of spins
	std::complex<double> sum = 0;
	for(int i=0;i<D_size[k];i++) sum -= double(2*(int((D_product[k][i] & (~lattice)).count())%2)-1) * D_coeff[k][i];
	return sum;
}

void ApplyOperator(int k){
	lattice ^= P_matrix[k];
}

#if !defined(PMR_LEGACY_WALK) && !defined(__FAST_MATH__)
// Incremental evaluation of a PMR walk. Define PMR_FULL_REPLAY to bypass segment reuse.
// Like the original evaluator, assumes a fixed Hamiltonian for the run.
namespace pmr_walk {
using State = std::bitset<N>;

class Diagonal {
    State previous;
    bool valid = false;
    std::vector<std::vector<int>> incident;
    std::vector<double> terms, sums;

public:
    Diagonal() {
#ifdef PMR_NO_DIAGONAL
        return;
#endif
        // Bound storage for dense Pauli strings. Fall back to CalcEnergy there.
        size_t entries = 0;
        for (int i = 0; i < D0_size; ++i) {
            entries += D0_product[i].count();
            if (entries > 8u * 1024 * 1024) return;
        }
        incident.resize(N);
        terms.resize(D0_size);
        sums.resize(D0_size + 1);
        for (int i = 0; i < D0_size; ++i)
            for (int b = 0; b < N; ++b)
                if (D0_product[i][b]) incident[b].push_back(i);
    }

    double energy() {
        if (incident.empty() || D0_size == 0) return CalcEnergy();
        const State changed = previous ^ lattice;
        int first = D0_size, last = -1;
        if (!valid || changed.count() > N / 4 + 1) {
            for (int i = 0; i < D0_size; ++i) {
                const bool odd = (D0_product[i] & ~lattice).count() % 2;
                terms[i] = (odd ? 1.0 : -1.0) * std::real(D0_coeff[i]);
            }
            first = 0;
            last = D0_size - 1;
            valid = true;
        } else {
            // A term toggles once per flipped site in its support, so even
            // intersections cancel, including multi-qubit permutations.
            for (int b = 0; b < N; ++b) if (changed[b]) {
                for (int i : incident[b]) {
                    terms[i] = -terms[i];
                    first = std::min(first, i);
                    last = std::max(last, i);
                }
            }
        }
        previous = lattice;
        // RemoveValue requires the same floating-point nodes as CalcEnergy.
        // Resume the ordered sum and stop only once the old tail is valid.
        for (int i = first; i < D0_size; ++i) {
            const double next = sums[i] - terms[i];
            if (i >= last && std::memcmp(&next, &sums[i+1], sizeof next) == 0) break;
            sums[i+1] = next;
        }
        return sums.back();
    }
};

struct Step {
    State arrival;
    std::complex<double> factor;
    double energy;
    int op;
};

class Walk {
    Diagonal diagonal;
    std::vector<Step> path;
    State root;
    double root_energy = 0;
    bool valid = false;

    void replay() {
        valid = false;
        Energies[0] = diagonal.energy();
        for (int i = 0; i < q; ++i) {
            ApplyOperator(Sq[i]);
            currD *= calc_d(Sq[i]);
            currD_partial[i+1] = currD;
            Energies[i+1] = diagonal.energy();
        }
    }

public:
    void evaluate() {
        currD = currD_partial[0] = 1;
#ifdef PMR_FULL_REPLAY
        return replay();
#endif
        // Limit the number of stored states for long, wide walks.
        if (size_t(q) > (64u * 1024 * 1024) / sizeof(Step)) return replay();

        // Compare the actual inputs, including after rejected proposals.
        // The sampler can restore its public arrays independently of this cache.
        const int old = int(path.size());
        int left = 0, tail = 0;
        if (valid && root == lattice) {
            while (left < old && left < q && path[left].op == Sq[left]) ++left;
            while (tail < old-left && tail < q-left &&
                   path[old-1-tail].op == Sq[q-1-tail]) ++tail;
            lattice = left ? path[left-1].arrival : root;
            if (tail) {
                // A matching suffix in an open walk can start at a different state.
                State join = lattice;
                for (int i = left; i < q-tail; ++i) join ^= P_matrix[Sq[i]];
                if (join != (old == tail ? root : path[old-tail-1].arrival)) tail = 0;
            }
        } else {
            root = lattice;
            root_energy = diagonal.energy();
            valid = true;
        }

        if (q > old) path.insert(path.end()-tail, q-old, Step{});
        if (q < old) path.erase(path.begin()+(q-tail), path.end()-tail);
        for (int i = left; i < q-tail; ++i) {
            ApplyOperator(Sq[i]);
            path[i] = Step{lattice, calc_d(Sq[i]), diagonal.energy(), Sq[i]};
        }
        if (tail) lattice = path.back().arrival;

        // Preserve multiplication order, even for complex or zero amplitudes.
        Energies[0] = root_energy;
        for (int i = 0; i < q; ++i) {
            Energies[i+1] = path[i].energy;
            currD *= path[i].factor;
            currD_partial[i+1] = currD;
        }
    }
};
} // namespace pmr_walk
#endif

void GetEnergies(){
#ifdef WORM_UPDATE
	z = lattice;
#endif
#if defined(PMR_LEGACY_WALK) || defined(__FAST_MATH__)
	currD = currD_partial[0] = 1;
	for(int i=0;i<q;i++){
		Energies[i] = CalcEnergy();
		ApplyOperator(Sq[i]);
		currD *= calc_d(Sq[i]);
		currD_partial[i+1] = currD;
	}
	Energies[q] = CalcEnergy();
#else
    static pmr_walk::Walk walk;
    walk.evaluate();
#endif
    currEnergy = Energies[0];
#ifdef DEFECT
	lattice ^= defect_tau; // open walk: z_q = P_tau z_0, so undo the defect to return to the base state
#endif
#ifdef WORM_UPDATE
	lattice ^= z; distance_from_identity = lattice.count();
	lattice = z;
#endif
}

ExExFloat GetWeight(){
	d->CurrentLength=0; GetEnergies();
	d->Rebuild(Energies, q+1, -beta);
	return d->divdiffs[q] * beta_pow_factorial[q] * REALW(currD);
}

ExExFloat UpdateWeight(){
	int i, j, notfound, n=d->CurrentLength; double value;
	GetEnergies(); memset(eoccupied,0,(q+1)*sizeof(int));
	for(i=0;i<n;i++){
	        notfound = 1; value = d->z[i];
		for(j=0;j<=q;j++) if(eoccupied[j]==0 && value == -beta*Energies[j]){ notfound = 0; break; }
		if(notfound) break; eoccupied[j] = 1;
	}
	if(i==0) d->CurrentLength=0; else while(n>i){ d->RemoveElement(); n--; }
	j=0; while(i<=q){ while(eoccupied[j]) j++; d->AddElement(-beta*Energies[j++]); i++; }
        return d->divdiffs[q] * beta_pow_factorial[q] * REALW(currD);
}

ExExFloat UpdateWeightReplace(double removeEnergy, double addEnergy){
	if(removeEnergy != addEnergy){
		if(d->RemoveValue(-beta*removeEnergy)) d->AddElement(-beta*addEnergy); else{
			std::cout << "Error: energy not found" << std::endl; exit(1);
		}
	}
	return d->divdiffs[q] * beta_pow_factorial[q] * REALW(currD); // use this value only when the values of q and currD are correct
}

ExExFloat UpdateWeightDel(double removeEnergy1, double removeEnergy2){
	if(d->RemoveValue(-beta*removeEnergy1) && d->RemoveValue(-beta*removeEnergy2))
		return d->divdiffs[q] * beta_pow_factorial[q] * REALW(currD);  // use this value only when the values of q and currD are correct
	else{
		std::cout << "Error: energy not found" << std::endl; exit(1);
	}
}

ExExFloat UpdateWeightIns(double addEnergy1, double addEnergy2){
	d->AddElement(-beta*addEnergy1); d->AddElement(-beta*addEnergy2);
	return d->divdiffs[q] * beta_pow_factorial[q] * REALW(currD);    // use this value only when the values of q and currD are correct
}

int NoRepetitionCheck(int* sequence, int r){ // check for absence of repetitions in a sequence of length r
	int i,j,rep = 1;
	for(i=0;i<r && rep;i++) for(j=0;j<i;j++) if(sequence[j]==sequence[i]){ rep = 0; break;}
	return rep;
}

void PickSubsequence(int r){ // randomly picks a sequential sub-sequence of length r from Sq
	int i,m; m = int(val(rng)*(q-r+1)); // m is random integer between 0 and q-r
	for(i=0;i<r;i++) Sq_subseq[i] = Sq[i+m];
	min_index = m; max_index = m+r-1;
}

int FindCycles(int r){  // find all cycles of length between lmin and lmax, each containing all operators of the array Sq_subseq of length r.
	int i,k,sum; std::bitset<Ncycles> curr; curr.set();
	for(i=0;i<r;i++) curr &= P_in_cycles[Sq_subseq[i]];
#ifndef EXHAUSTIVE_CYCLE_SEARCH
	for(i=0;i<Ncycles;i++) if(curr[i]) if(cycle_len[i]<lmin || cycle_len[i]>lmax) curr.reset(i);
#endif
	found_cycles = curr.count();
	if(found_cycles > 0){
		k = int(val(rng)*found_cycles);
		i=sum=0; while(sum <= k) sum += curr[i++]; i--;
		return i;
	} else return -1;
}

void init_rng(){
#ifdef EXACTLY_REPRODUCIBLE
	rng_seed = 1000 + mpi_rank;
#else
	rng_seed = rd();
#endif
	rng.seed(rng_seed);
}

void init_basic(){
	double curr2=1; ExExFloat curr1; beta_pow_factorial[0] = curr1; factorial[0] = curr2;
	for(int k=1;k<qmax;k++){ curr1*=(-double(beta))/k; curr2*=k; beta_pow_factorial[k] = curr1; factorial[k] = curr2;}
	zero -= zero; currWeight = GetWeight();
}

void init(){
	int i,j; double curr2=1; ExExFloat curr1; beta_pow_factorial[0] = curr1; factorial[0] = curr2;
	for(q=1;q<qmax;q++){ curr1*=(-double(beta))/q; curr2*=q; beta_pow_factorial[q] = curr1; factorial[q] = curr2;}
	zero -= zero;
	lattice = 0; for(i=N-1;i>=0;i--) if(dice2(rng)) lattice.set(i);
#ifdef INIT_SZ0
	{ // random initial state with exactly N/2 up spins (Sz = 0 sector)
		int perm_[N]; for(i=0;i<N;i++) perm_[i] = i; std::shuffle(perm_,perm_+N,rng);
		lattice = 0; for(i=0;i<N/2;i++) lattice.set(perm_[i]);
	}
#endif
	z = lattice; q=0;
	currWeight = GetWeight();
	for(i=0;i<Ncycles;i++) cycle_len[i] = cycles[i].count();
	cycle_min_len = 64; for(i=0;i<Ncycles;i++) cycle_min_len = min(cycle_min_len,cycle_len[i]);
	cycle_max_len = 0; for(i=0;i<Ncycles;i++) cycle_max_len = max(cycle_max_len,cycle_len[i]);
#ifdef WORM_UPDATE
	for(i=0;i<Ncycles;i++) cycles_used[i] = 1;
#else
	for(i=0;i<Ncycles;i++) cycles_used[i] = 0;
#endif
	pmr_index_cycles(cycles, P_in_cycles);
	for(i=0;i<N_all_observables;i++) in_bin_sum[i] = 0; in_bin_sum_sgn = 0;
	for(i=0;i<N_all_observables;i++) valid_observable[i] = 0;
#ifdef MEASURE_CUSTOM_OBSERVABLES
	for(i=0;i<Nobservables;i++) valid_observable[i] = 1;
#endif
#ifdef MEASURE_H
	valid_observable[Nobservables] = 1;
#endif
#ifdef MEASURE_H2
	valid_observable[Nobservables + 1] = 1;
#endif
#ifdef MEASURE_HDIAG
	valid_observable[Nobservables + 2] = 1;
#endif
#ifdef MEASURE_HDIAG2
	valid_observable[Nobservables + 3] = 1;
#endif
#ifdef MEASURE_HOFFDIAG
	valid_observable[Nobservables + 4] = 1;
#endif
#ifdef MEASURE_HOFFDIAG2
	valid_observable[Nobservables + 5] = 1;
#endif
#ifdef MEASURE_Z_MAGNETIZATION
	valid_observable[Nobservables + 6] = 1;
#endif
#ifdef MEASURE_Z_MAGNETIZATION2
	valid_observable[Nobservables + 7] = 1;
#endif
}

#ifdef DEFECT
int defect_insert(){ // rotate the closed walk to a random base point z_m (always valid), then append the defect word
	std::vector<int> w = defect_word; int L = w.size(), i, m, q0 = q;
	if(q0 + L >= qmax) return 0;
	std::bitset<N> lat0 = lattice; memcpy(Sq_saved,Sq,q0*sizeof(int));
	for(int att=0; att<1000000; att++){
		std::shuffle(w.begin(),w.end(),rng);
		lattice = lat0;
		if(q0 == 0){ std::string b = lattice.to_string(); std::shuffle(b.begin(),b.end(),rng); lattice = std::bitset<N>(b); m = 0; }
		else{ m = int(val(rng)*q0); for(i=0;i<m;i++) ApplyOperator(Sq_saved[i]); }
		for(i=0;i<q0;i++) Sq[i] = Sq_saved[(i+m)%q0];
		for(i=0;i<L;i++) Sq[q0+i] = w[i]; q = q0 + L; z = lattice;
		currWeight = GetWeight(); if(REALW(currD) != 0) return 1;
	}
	lattice = lat0; z = lattice; memcpy(Sq,Sq_saved,q0*sizeof(int)); q = q0; currWeight = GetWeight();
	return 0;
}
#endif

double Metropolis(ExExFloat newWeight){
	return min(1.0,fabs((newWeight/currWeight).get_double()));
}

#if defined(TIMED_BLOCK) || defined(FLIP_CLUSTER)
#include "timed_block.hpp"   // opt-in timed block heat bath for closed walks; also provides the time lift
#endif
#ifdef FLIP_CLUSTER
#include "flip_cluster.hpp"  // opt-in spin-flip cluster heat bath for closed walks
#ifdef FLIP_CLUSTER_ONLY
#define FLIP_CLUSTER_HOOK { flip_cluster_update(); return; }
#else
#define FLIP_CLUSTER_HOOK { static unsigned long long fcalls_ = 0; if(++fcalls_ % (FLIP_CLUSTER_PERIOD) == 0) flip_cluster_update(); }
#endif
#else
#define FLIP_CLUSTER_HOOK
#endif
#ifdef TIMED_BLOCK
#ifdef TIMED_BLOCK_ONLY
#define TIMED_BLOCK_HOOK { timed_block_update(); return; }
#else
#define TIMED_BLOCK_HOOK { FLIP_CLUSTER_HOOK static unsigned long long calls_ = 0; if(++calls_ % (TIMED_BLOCK_PERIOD) == 0) timed_block_update(); }
#endif
#else
#define TIMED_BLOCK_HOOK FLIP_CLUSTER_HOOK
#endif

#ifdef PMR_V37
unsigned long long v37_changes=0;
// Select independently of the current configuration. Keep the host
// absolute-real weight, finite-order cutoff, and any fixed root sector.
void v37_update(){
    int sector=-1;
#ifdef NO_SPIN_FLIP
    sector=int(lattice.count());
#endif
    static const auto model=pmr37::spin_model(N,Nop,P_matrix,D0_size,D0_product,D0_coeff,
                               D_size,D_product,D_coeff);
    static const bool real=model.is_real();
    static thread_local std::unique_ptr<pmr37::SpinHalf> native;
    if(!native || native->sector()!=sector || native->inverse_temperature()!=beta)
        native.reset(new pmr37::SpinHalf(model,beta,sector));
    auto& engine=*native;
    pmr37::List root(N), word(Sq,Sq+q);
    for(int i=0;i<N;++i) root[i]=lattice[i];
    const auto previous=lattice;
    const auto old_word=word;
#ifdef DEFECT
    // Mark a uniformly random prefix. Require it to close and keep
    // the rest of the word fixed so the defect displacement is unchanged.
    int cut=std::uniform_int_distribution<int>(0,q)(rng);
    std::bitset<N> delta;
    for(int i=0;i<cut;i++) delta ^= P_matrix[Sq[i]];
    if(delta.any()) return;
    word.resize(cut);
#endif
    double correction;
    const auto seed=std::uint64_t(rng())<<32;
    if(!engine.draw(root,word,seed^rng(),correction,pmr37::host_move)) return;
#ifdef DEFECT
    word.insert(word.end(),old_word.begin()+cut,old_word.end());
    // Include selection of the reverse mark at the new prefix length.
    correction+=std::log((q+1.)/(word.size()+1.));
#endif
    if(word.size()>=qmax){ qmax_achieved=1; return; }
    auto proposal=lattice;
    for(int i=0;i<N;++i) proposal[i]=root[i];
#ifdef NO_SPIN_FLIP
    if(proposal.count()!=previous.count()) return;
#endif
    double before=currWeight.log_magnitude();
    lattice=z=proposal;
    q=int(word.size()); std::copy(word.begin(),word.end(),Sq);
    auto weight=GetWeight();
    // For the ordinary real trace the inner transition already samples
    // the exact physical weight. Only different measures need a correction.
#if defined(DEFECT) || defined(ENERGY_TABLE)
    const bool exact=false;
#elif defined(ABS_WEIGHTS)
    const bool exact=true;
#else
    const bool exact=real;
#endif
    if(exact || std::log(val(rng)) < weight.log_magnitude()-before+correction){
        currWeight=weight;
        ++v37_changes;
    }else{
        lattice=z=previous;
        q=int(old_word.size()); std::copy(old_word.begin(),old_word.end(),Sq);
        currWeight=GetWeight();
    }
}
#endif
#ifdef WORM_UPDATE

#define WORM_BREAK_PROBABILITY 0.1

int worm_exit_check(){
	int r = save_data_flag;
#ifdef WORM_BREAK_PROBABILITY
	if(val(rng) < WORM_BREAK_PROBABILITY) r = 1;
#endif
	return r;
}

void worm_update(){  // employing worm update in addition to other updates
	int i,m,p,r,u; double oldE, oldE2, v = Nop>0 ? val(rng) : 1; ExExFloat newWeight;
	if(v < 0.3){ //local move
		if(v<0.1 && q>=2){ // attempt to swap Sq[m] and Sq[m+1]
			m = int(val(rng)*(q-1)); // m is between 0 and (q-2)
			if(Sq[m]!=Sq[m+1]){
				oldE = Energies[m+1]; old_currD = currD;
				p = Sq[m]; Sq[m] = Sq[m+1]; Sq[m+1] = p; GetEnergies(); newWeight = UpdateWeightReplace(oldE,Energies[m+1]);
				if(val(rng) < Metropolis(newWeight)) currWeight = newWeight; else {
					Sq[m+1] = Sq[m]; Sq[m] = p; currD = old_currD;
					UpdateWeightReplace(Energies[m+1],oldE); Energies[m+1] = oldE;
				}
			}
		} else if(v<0.2){ // attempt to delete Sq[m] and Sq[m+1]
			if(q>=2){
				m = int(val(rng)*(q-1)); // m is between 0 and (q-2)
				if(Sq[m]==Sq[m+1]){
					oldE = Energies[m]; oldE2 = Energies[m+1]; old_currD = currD;
					memcpy(Sq_backup,Sq,q*sizeof(int)); memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
					for(i=m;i<q-2;i++) Sq[i] = Sq[i+2]; q-=2;
					GetEnergies(); newWeight = UpdateWeightDel(oldE,oldE2);
					if(val(rng) < Metropolis(newWeight)/Nop) currWeight = newWeight; else{
						q+=2; memcpy(Sq,Sq_backup,q*sizeof(int)); memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
						currD = old_currD; UpdateWeightIns(oldE,oldE2);
					}
				}
			}
		} else{
			if(q+2<qmax){ // attempt to insert Sq[m] and Sq[m+1]
				m = int(val(rng)*(q+1)); // m is between 0 and q
				memcpy(Sq_backup,Sq,q*sizeof(int)); memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
				old_currD = currD; p = diceNop(rng);
				for(i=q-1;i>=m;i--) Sq[i+2] = Sq[i]; q+=2; Sq[m] = Sq[m+1] = p;
				GetEnergies(); newWeight = UpdateWeightIns(Energies[m],Energies[m+1]);
				if(val(rng) < Metropolis(newWeight)) currWeight = newWeight; else{
					q-=2; memcpy(Sq,Sq_backup,q*sizeof(int)); memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
					currD = old_currD; d->RemoveElement(); d->RemoveElement();
				}
			} else qmax_achieved = 1;
		}
	} else if(v < 0.4){ // attempt to insert a randomly chosen single permutation operator
		if(q+1<qmax){
			saved_distance_from_identity = distance_from_identity;
			m = int(val(rng)*(q+1)); // m is between 0 and q
			memcpy(Sq_backup,Sq,q*sizeof(int)); memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
			old_currD = currD; p = diceNop(rng);
			for(i=q-1;i>=m;i--) Sq[i+1] = Sq[i]; q++; Sq[m] = p; newWeight = UpdateWeight();
			if(saved_distance_from_identity && distance_from_identity && worm_exit_check()){
				q=q_saved; memcpy(Sq,Sq_saved,q_saved*sizeof(int));
				currWeight = UpdateWeight();
			} else if(val(rng) < Metropolis(newWeight)){
				currWeight = newWeight;
				if(saved_distance_from_identity == 0){
					memcpy(Sq_saved,Sq_backup,(q-1)*sizeof(int)); q_saved = q-1;
				}				
			} else{
				q--; memcpy(Sq,Sq_backup,q*sizeof(int)); memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
				currD = old_currD; UpdateWeight();
			}
		} else qmax_achieved = 1;
	} else if(v < 0.5){ // attempt to remove a randomly chosen single permutation operator
		if(q>0){
			saved_distance_from_identity = distance_from_identity;
			m = int(val(rng)*q); p = Sq[m]; // m is between 0 and (q-1)
			old_currD = currD; memcpy(Sq_backup,Sq,q*sizeof(int)); memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
			for(i=m;i<q-1;i++) Sq[i] = Sq[i+1]; q--; newWeight = UpdateWeight();
			if(saved_distance_from_identity && distance_from_identity && worm_exit_check()){
				q=q_saved; memcpy(Sq,Sq_saved,q_saved*sizeof(int));
				currWeight = UpdateWeight();
			} else if(val(rng) < Metropolis(newWeight)/Nop){
				currWeight = newWeight;
				if(saved_distance_from_identity == 0){
					memcpy(Sq_saved,Sq_backup,(q+1)*sizeof(int)); q_saved = q+1;
				}
			} else{
				q++; memcpy(Sq,Sq_backup,q*sizeof(int)); memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
				currD = old_currD; UpdateWeight();
			}
		}
	} else if(v < 0.6){ // attempting a fundamental cycle completion
		int oldq, j = 0, inv_pr; double wfactor;
		u = geometric_int(rng); // a random integer u is picked according to geometric distribution
		if(q >= u+rmin){
			inv_pr = min(rmax,q-u)-(rmin)+1;
			r = int(val(rng)*inv_pr) + (rmin);  // r is random integer between rmin and min(rmax,q-u)
			PickSubsequence(r+u); // indexes of the subsequence are min_index, min_index+1,..., max_index=min_index+r+u-1
			std::shuffle(Sq_subseq,Sq_subseq+r+u,rng);
			if(NoRepetitionCheck(Sq_subseq,r)){
				for(i=0;i<u;i++) Sq_gaps[i] = Sq_subseq[i+r];
				m = FindCycles(r);
				if(found_cycles > 0){ // cycles[m] is one of the found cycles, containing all the operators of Sq_subseq
					P = cycles[m]; for(i=0;i<r;i++) P.reset(Sq_subseq[i]);
					p = P.count(); // here, p is length of the complement sequence S'
					if(q+p-r < qmax){
						memcpy(Sq_backup,Sq,q*sizeof(int)); oldq = q;
						if(r<p)	     for(i=q-1;i>max_index;i--) Sq[i+p-r] = Sq[i]; // shift the values to the right
						else if(r>p) for(i=max_index+1;i<q;i++) Sq[i+p-r] = Sq[i]; // shift the values to the left
						for(i=0;i<p;i++){ while(!P.test(j)) j++; Sq_subseq[i] = Sq[min_index+i] = j++;}
						for(i=0;i<u;i++) Sq[min_index+p+i] = Sq_gaps[i]; // S' contains the remaining operators
						std::shuffle(Sq+min_index,Sq+min_index+p+u,rng);
						q += p-r; // the length q may have changed
						newWeight = UpdateWeight();
						wfactor = found_cycles; FindCycles(p); wfactor /= found_cycles;
						wfactor *= factorial[p]/factorial[r];
						wfactor *= inv_pr; inv_pr = min(rmax,q-u)-(rmin)+1; wfactor /= inv_pr;
						if(val(rng) < Metropolis(newWeight*wfactor)){
							currWeight = newWeight; cycles_used[m] = 1;
						} else{
							q = oldq; memcpy(Sq,Sq_backup,q*sizeof(int)); currWeight = UpdateWeight();
						}
					} else qmax_achieved = 1;
				}
			}
		}
	} else if(v < 0.9){ // attempting a block swap
		if(q>=2 && distance_from_identity==0){
			m = q==2 ? 0 : int(val(rng)*(q-1)); // m is between 0 and (q-2)
			lattice_backup = lattice;
			oldE = currEnergy; for(i=0;i<=m;i++) ApplyOperator(Sq[i]);
			for(i=0;i<=m;i++)  Sq_backup[q-1-m+i] = Sq[i];
			for(i=m+1;i<q;i++) Sq_backup[i-m-1] = Sq[i];
			for(i=0;i<q;i++) { p = Sq[i]; Sq[i] = Sq_backup[i]; Sq_backup[i] = p;}
			memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
			GetEnergies(); newWeight = UpdateWeightReplace(oldE,currEnergy);
			if(val(rng) < Metropolis(newWeight)) currWeight = newWeight; else{
				UpdateWeightReplace(currEnergy,oldE); currEnergy = oldE;
				lattice = lattice_backup; memcpy(Sq,Sq_backup,q*sizeof(int));
				memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
			}
		}
	} else if(distance_from_identity==0){ // flip of a random spin
#ifdef NO_SPIN_FLIP
		return; // same restriction as in the ordinary update
#endif
		p = diceN(rng);	lattice.flip(p); newWeight = UpdateWeight();
		if(val(rng) < Metropolis(newWeight)) currWeight = newWeight;
			else { lattice.flip(p); currWeight = UpdateWeight();}
	}
}

void update(){
	if(save_data_flag){ save_QMC_data(); exit(0); }
	TIMED_BLOCK_HOOK
#ifdef PMR_V37
    if(val(rng)<.125){ v37_update(); return; }
#endif
	do worm_update(); while(distance_from_identity);
}

#else

void update(){
	if(save_data_flag){ save_QMC_data(); exit(0); };
	TIMED_BLOCK_HOOK
#ifdef PMR_V37
    if(val(rng)<.125){ v37_update(); return; }
#endif
	int i,m,p,r,u,oldq,cont; double oldE, oldE2, v = Nop>0 ? val(rng) : 1; ExExFloat newWeight; double Rfactor;
	if(v < 0.8){ // composite update
		Rfactor = 1; oldq = q; memcpy(Sq_backup,Sq,q*sizeof(int)); memcpy(cycles_used_backup,cycles_used,Ncycles*sizeof(int));
		newWeight = currWeight;
		do{
			cont = 0; v = val(rng);
			if(v < 0.25){ // attempt to swap Sq[m] and Sq[m+1]
				if(q>=2){
					m = int(val(rng)*(q-1)); // m is between 0 and (q-2)
					if(Sq[m]!=Sq[m+1]){
						oldE = Energies[m+1]; old_currD = currD;
						p = Sq[m]; Sq[m] = Sq[m+1]; Sq[m+1] = p;
						GetEnergies();
						newWeight = UpdateWeightReplace(oldE,Energies[m+1]);
						if(REALW(currD) == 0) cont = 1;
					}
				}
			} else if(v < 0.5){ // attempt to delete Sq[m] and Sq[m+1]
				if(q>=2){
					m = int(val(rng)*(q-1)); // m is between 0 and (q-2)
					if(Sq[m]==Sq[m+1]){
						oldE = Energies[m]; oldE2 = Energies[m+1]; old_currD = currD;
						for(i=m;i<q-2;i++) Sq[i] = Sq[i+2]; q-=2;
						GetEnergies(); Rfactor /= Nop;
						newWeight = UpdateWeightDel(oldE,oldE2);
						if(REALW(currD) == 0) cont = 1;
					}
				}
			} else if(v < 0.75){
				if(q+2<qmax){ // attempt to insert Sq[m] and Sq[m+1]
					m = int(val(rng)*(q+1)); // m is between 0 and q
					old_currD = currD; p = diceNop(rng);
					for(i=q-1;i>=m;i--) Sq[i+2] = Sq[i]; q+=2; Sq[m] = Sq[m+1] = p;
					GetEnergies(); Rfactor *= Nop;
					newWeight = UpdateWeightIns(Energies[m],Energies[m+1]);
					if(REALW(currD) == 0) cont = 1;
				} else qmax_achieved = 1;
			} else{ // attempting a fundamental cycle completion
				int j = 0, inv_pr; double wfactor;
				u = geometric_int(rng); // a random integer u is picked according to geometric distribution
				if(q >= u+rmin){
					inv_pr = min(rmax,q-u)-(rmin)+1;
					r = int(val(rng)*inv_pr) + (rmin);  // r is random integer between rmin and min(rmax,q-u)
					PickSubsequence(r+u); // indexes of the subsequence are min_index, min_index+1,..., max_index=min_index+r+u-1
					std::shuffle(Sq_subseq,Sq_subseq+r+u,rng);
					if(NoRepetitionCheck(Sq_subseq,r)){
						for(i=0;i<u;i++) Sq_gaps[i] = Sq_subseq[i+r];
						m = FindCycles(r);
						if(found_cycles > 0){ // cycles[m] is one of the found cycles, containing all the operators of Sq_subseq
							P = cycles[m]; for(i=0;i<r;i++) P.reset(Sq_subseq[i]);
							p = P.count(); // here, p is length of the complement sequence S'
							if(q+p-r < qmax){
								if(r<p)	     for(i=q-1;i>max_index;i--) Sq[i+p-r] = Sq[i]; // shift the values to the right
								else if(r>p) for(i=max_index+1;i<q;i++) Sq[i+p-r] = Sq[i]; // shift the values to the left
								for(i=0;i<p;i++){ while(!P.test(j)) j++; Sq_subseq[i] = Sq[min_index+i] = j++;}
								for(i=0;i<u;i++) Sq[min_index+p+i] = Sq_gaps[i]; // S' contains the remaining operators
								std::shuffle(Sq+min_index,Sq+min_index+p+u,rng);
								q += p-r; // the length q may have changed
								newWeight = UpdateWeight();
								wfactor = found_cycles; FindCycles(p); wfactor /= found_cycles;
								wfactor *= factorial[p]/factorial[r];
								wfactor *= inv_pr; inv_pr = min(rmax,q-u)-(rmin)+1; wfactor /= inv_pr;
								Rfactor *= wfactor;
								cycles_used[m] = 1;
								if(REALW(currD) == 0) cont = 1;
							} else qmax_achieved = 1;
						}
					}
				}
			}
		} while(cont &&
#ifdef HURRY_ON_SIGTERM
			!save_data_flag &&
#endif
			val(rng) > COMPOSITE_UPDATE_BREAK_PROBABILITY);
		if(REALW(currD) != 0 && val(rng) < Metropolis(newWeight*Rfactor)){
			currWeight = newWeight;
		} else{
			q = oldq;
			memcpy(Sq,Sq_backup,q*sizeof(int));
			memcpy(cycles_used,cycles_used_backup,Ncycles*sizeof(int));
			currWeight = UpdateWeight();
		}
	}
#ifdef DEFECT
	else if(v < 0.9 && q>=1){ // cyclic rotation of an open walk: the base moves to the k-th point of the doubled cycle
		int k = 1 + int(val(rng)*(2*q-1)); // k in 1..2q-1, so the proposal is symmetric (inverse of k is 2q-k)
		lattice_backup = lattice; memcpy(Sq_backup,Sq,q*sizeof(int));
		if(k >= q){ lattice ^= defect_tau; k -= q; }
		for(i=0;i<k;i++) ApplyOperator(Sq_backup[i]);
		for(i=0;i<q;i++) Sq[i] = Sq_backup[(i+k)%q];
		newWeight = GetWeight();
		if(REALW(currD) != 0 && val(rng) < Metropolis(newWeight)){ z = lattice; currWeight = newWeight; }
		else{ lattice = lattice_backup; z = lattice; memcpy(Sq,Sq_backup,q*sizeof(int)); currWeight = GetWeight(); }
	}
#else
	else if(v < 0.9 && q>=2){ // attempting a block swap
		m = q==2 ? 0 : int(val(rng)*(q-1)); // m is between 0 and (q-2)
		oldE = currEnergy; for(i=0;i<=m;i++) ApplyOperator(Sq[i]);
		for(i=0;i<=m;i++)  Sq_backup[q-1-m+i] = Sq[i];
		for(i=m+1;i<q;i++) Sq_backup[i-m-1] = Sq[i];
		for(i=0;i<q;i++) { p = Sq[i]; Sq[i] = Sq_backup[i]; Sq_backup[i] = p;}
		memcpy(Energies_backup,Energies,(q+1)*sizeof(double));
		GetEnergies(); newWeight = UpdateWeightReplace(oldE,currEnergy);
		if(val(rng) < Metropolis(newWeight)){
			z = lattice; currWeight = newWeight;
		} else{ UpdateWeightReplace(currEnergy,oldE); currEnergy = oldE;
			lattice = z; memcpy(Sq,Sq_backup,q*sizeof(int));
			memcpy(Energies,Energies_backup,(q+1)*sizeof(double));
		}
	}
#endif
	else{ // flip of a random spin
#ifdef NO_SPIN_FLIP
		return; // sample a fixed Sz sector (single flips change Sz); use with INIT_SZ0
#endif
		p = diceN(rng);	lattice.flip(p); newWeight = UpdateWeight();
		if(val(rng) < Metropolis(newWeight)) { z = lattice; currWeight = newWeight;}
			else { lattice.flip(p); currWeight = UpdateWeight();}
	}
}

#endif

#ifdef MEASURE_CUSTOM_OBSERVABLES

std::complex<double> calc_MD0(int n){ // calculate <z | MD_0 | z> for the current configuration of spins and observable n
	std::complex<double> sum = 0;
	for(int i=0;i<MD0_size[n];i++) sum -= double(2*(int((MD0_product[n][i] & (~lattice)).count())%2)-1) * MD0_coeff[n][i];
	return sum;
}

std::complex<double> calc_MD(int n, int k){ // calculate d_k = <z | MD_k | z> for the current configuration of spins and observable n
	std::complex<double> sum = 0;
	for(int i=0;i<MD_size[n][k];i++) sum -= double(2*(int((MD_product[n][k][i] & (~lattice)).count())%2)-1) * MD_coeff[n][k][i];
	return sum;
}


#ifndef PUBLIC_ESTIMATOR
//
// Word-marginalized (Rao-Blackwellized) estimator, Theorem 3 of the canonical-estimator note.
// For an off-diagonal term A~(y) P_sigma of observable n, with window length L = minimal word length of sigma,
// on the event z_{q-L} = P_sigma z_q:
//     X_RB = Re(V_pi A~(y)) f[pi] / sum_{v in W_L(x->y)} Re(V_pi V_v) f[pi u v],
// where pi is the prefix walk (first q-L+1 states), y = z_q (= lattice), x = z_{q-L}, and v runs over ALL walks
// of length L from x to y built from Hamiltonian permutations with nonzero D at every step.
// The words (operator sequences of length L whose product is P_sigma) are found once at start-up and stored in a trie.
// Compile with -DPUBLIC_ESTIMATOR to recover the original single-word estimator.
//
#ifdef ABS_WEIGHTS
#error "The word-marginalized estimator is implemented for REALW = std::real only"
#endif
#ifndef RB_MAX_WORDS
#define RB_MAX_WORDS 2000000
#endif
#include<vector>
#include<sstream>
// A term may carry several window lengths ("levels") L_1 < L_2 < ...: the minimal word length, plus optional
// longer ones listed in rb_levels.txt (lines "Oxxx.txt L2 L3 ..."). For the current end state y, the estimator
// uses the shortest level ell(y) that has at least one valid completion x -> y. Since ell(y) depends only on y,
// the estimator remains unbiased provided every y in the support has a valid completion at some listed level.
struct RBNode { int op; std::vector<int> child; };
struct RBLevel { int L; long nwords; std::vector<RBNode> trie; std::vector<unsigned> mark; };
struct RBTerm { std::bitset<N> sigma; std::vector<RBLevel> lev; };
std::vector<RBTerm> rb_terms[Nobservables];
int rb_maxflip = 1;
unsigned rb_stamp = 0;

double CalcEnergyZ(const std::bitset<N>& zz){
	std::complex<double> sum = 0;
	for(int i=0;i<D0_size;i++) sum -= double(2*(int((D0_product[i] & (~zz)).count())%2)-1) * D0_coeff[i];
	return sum.real();
}

std::complex<double> calc_dZ(int k, const std::bitset<N>& zz){
	std::complex<double> sum = 0;
	for(int i=0;i<D_size[k];i++) sum -= double(2*(int((D_product[k][i] & (~zz)).count())%2)-1) * D_coeff[k][i];
	return sum;
}

void rb_words_rec(const std::bitset<N>& rem, int left, std::vector<int>& cur, std::vector<std::vector<int>>& words){
	if(left == 0){ if(rem.none()) words.push_back(cur); return; }
	if((int)rem.count() > rb_maxflip*left) return;               // cannot reach the target in the remaining steps
	for(int k=0;k<Nop;k++){
		cur.push_back(k); rb_words_rec(rem ^ P_matrix[k], left-1, cur, words); cur.pop_back();
		if((long)words.size() > RB_MAX_WORDS) return;
	}
}

int rb_build_level(RBLevel& lv, const std::bitset<N>& sigma, int L){
	std::vector<std::vector<int>> words; std::vector<int> cur;
	rb_words_rec(sigma, L, cur, words);
	if((long)words.size() > RB_MAX_WORDS){ std::cout << "Error: more than RB_MAX_WORDS words of length " << L << std::endl; exit(1); }
	lv.L = L; lv.nwords = words.size(); lv.trie.clear();
	RBNode root; root.op = -1; lv.trie.push_back(root);
	for(auto& w : words){
		int node = 0;
		for(int op : w){
			int found = -1;
			for(int c : lv.trie[node].child) if(lv.trie[c].op == op){ found = c; break; }
			if(found < 0){ RBNode nd; nd.op = op; lv.trie.push_back(nd); found = lv.trie.size()-1; lv.trie[node].child.push_back(found); }
			node = found;
		}
	}
	lv.mark.assign(lv.trie.size(), 0);
	return words.size();
}

void rb_init(){
	int n,k,i,L,Lmin; std::bitset<N> sigma;
	for(k=0;k<Nop;k++) rb_maxflip = max(rb_maxflip,(int)P_matrix[k].count());
	std::vector<int> extra[Nobservables];
	{ std::ifstream f("rb_levels.txt"); std::string line;
	  while(std::getline(f,line)){ std::istringstream ss(line); std::string name; ss >> name;
		for(n=0;n<Nobservables;n++) if(Mnames[n] == name || Mnames[n] == name + ".txt"){ while(ss >> L) extra[n].push_back(L); } } }
	for(n=0;n<Nobservables;n++) for(k=0;k<MNop[n];k++){
		RBTerm t; sigma = 0;
		for(i=0;i<Nop;i++) if(MP[n][k].test(i)) sigma ^= P_matrix[i];
		t.sigma = sigma;
		Lmin = (sigma.count() + rb_maxflip - 1)/rb_maxflip; if(Lmin < 1) Lmin = 1;
		for(L=Lmin; L<=(int)MP[n][k].count(); L++){ // the word chosen by prepare.cpp is an upper bound on the minimal length
			RBLevel lv; if(rb_build_level(lv, sigma, L) > 0){ t.lev.push_back(lv); break; }
		}
		for(int Le : extra[n]) if(!t.lev.empty() && Le > t.lev.back().L){ RBLevel lv; if(rb_build_level(lv, sigma, Le) > 0) t.lev.push_back(lv); }
		rb_terms[n].push_back(t);
	}
}

// pass 1: mark trie nodes lying on a valid completion from x (bit operations only); returns 1 if any
int rb_mark(RBLevel& lv, int node, const std::bitset<N>& zz, int depth){
	int any = 0;
	for(int c : lv.trie[node].child){
		int op = lv.trie[c].op; std::bitset<N> z2 = zz ^ P_matrix[op];
		if(calc_dZ(op, z2) == 0.0) continue;
		if(depth+1 == lv.L || rb_mark(lv, c, z2, depth+1)){ lv.mark[c] = rb_stamp; any = 1; }
	}
	return any;
}

ExExFloat rb_den; std::complex<double> rb_Vpi;

// pass 2: divided differences along the marked (valid) completions only
void rb_dfs(const RBLevel& lv, int node, const std::bitset<N>& zz, std::complex<double> V, int depth){
	for(int c : lv.trie[node].child){
		if(lv.mark[c] != rb_stamp) continue;
		int op = lv.trie[c].op;
		std::bitset<N> z2 = zz ^ P_matrix[op];
		std::complex<double> dk = calc_dZ(op, z2); // same convention as GetEnergies(): d_k is evaluated after applying P_k
		d->AddElement(-beta*CalcEnergyZ(z2));
		if(depth+1 == lv.L) rb_den += d->divdiffs[q]*beta_pow_factorial[q]*std::real(rb_Vpi*V*dk);
		else rb_dfs(lv, c, z2, V*dk, depth+1);
		d->RemoveElement();
	}
}

double rb_term_value(int n, int k){ // contribution of off-diagonal term k of observable n for the current configuration
	RBTerm& t = rb_terms[n][k]; int i, j, L, nl = t.lev.size();
	if(nl == 0) return 0;
	// cheap test first: does the window of any level close on sigma?
	int anyev = 0; std::bitset<N> acc = 0; int done = 0;
	int ev[16] = {0};
	for(j=0;j<nl && j<16;j++){
		L = t.lev[j].L; if(L > q) break;
		for(i=q-1-done;i>=q-L;i--) acc ^= P_matrix[Sq[i]];
		done = L; ev[j] = (acc == t.sigma); anyev |= ev[j];
	}
	if(!anyev) return 0;
	std::bitset<N> x = lattice ^ t.sigma;
	for(j=0;j<nl;j++){ // ell(y): shortest level with a valid completion
		rb_stamp++; if(rb_stamp == 0) rb_stamp = 1;
		if(rb_mark(t.lev[j], 0, x, 0)) break;
	}
	if(j == nl || !ev[j]) return 0;
	RBLevel& lv = t.lev[j]; L = lv.L;
	rb_Vpi = currD_partial[q-L];
	ExExFloat fpi = d->divdiffs[q-L]*beta_pow_factorial[q-L];
	for(i=0;i<L;i++) d->RemoveElement();
	rb_den = zero;
	rb_dfs(lv, 0, x, 1.0, 0);
	for(i=q-L+1;i<=q;i++) d->AddElement(-beta*Energies[i]);  // restore the full walk
	return std::real(rb_Vpi*calc_MD(n,k)) * (fpi/rb_den).get_double();
}
#endif

#endif

double measure_H(){
	double R = d->z[q]/(-beta);
	if(q > 0) R += (d->divdiffs[q-1]/d->divdiffs[q]).get_double()*q/(-beta);
	return R;
}

double measure_H2(){
	double R = (d->z[q]/(-beta))*(d->z[q]/(-beta));
	if(q>0) R += (d->z[q]/(-beta) + d->z[q-1]/(-beta))*(d->divdiffs[q-1]/d->divdiffs[q]).get_double()*q/(-beta);
	if(q>1) R += (d->divdiffs[q-2]/d->divdiffs[q]).get_double()*(q*(q-1))/(-beta)/(-beta);
	return R;
}

double measure_Hdiag(){
	return currEnergy;
}

double measure_Hdiag2(){
	return currEnergy*currEnergy;
}

double measure_Hoffdiag(){
	double R = 0;
	if(q > 0) R += (d->divdiffs[q-1]/d->divdiffs[q]).get_double()*q/(-beta);
	return R;
}

double measure_Hoffdiag2(){
	double R = (d->z[q]/(-beta))*(d->z[q]/(-beta)) + currEnergy*(currEnergy - 2*measure_H());
	if(q>0) R += (d->z[q]/(-beta) + d->z[q-1]/(-beta))*(d->divdiffs[q-1]/d->divdiffs[q]).get_double()*q/(-beta);
	if(q>1) R += (d->divdiffs[q-2]/d->divdiffs[q]).get_double()*(q*(q-1))/(-beta)/(-beta);
	return R;
}

double measure_Z_magnetization(){
	return (2.0*lattice.count() - N)/N; // this value is between -1 and 1
}

double measure_Z_magnetization2(){
	double m = measure_Z_magnetization();
	return m*m;
}

std::string name_of_observable(int n){
	std::string s;
	if(n < Nobservables){
#ifdef MEASURE_CUSTOM_OBSERVABLES
		s = Mnames[n];
#endif
	} else switch(n-Nobservables){
			case 0: s = "H";             break;
			case 1: s = "H^2";           break;
			case 2: s = "H_{diag}";      break;
			case 3: s = "H_{diag}^2";    break;
			case 4: s = "H_{offdiag}";   break;
			case 5: s = "H_{offdiag}^2"; break;
			case 6: s = "Z_magnetization"; break;
			case 7: s = "Z_magnetization^2"; break;
	}
	return s;
}

double measure_observable(int n){
	double R = 0;
	if(valid_observable[n]){
		if(n < Nobservables){
#ifdef MEASURE_CUSTOM_OBSERVABLES
			int k, fired = 0;
			std::complex<double> T = calc_MD0(n);
#ifdef PUBLIC_ESTIMATOR
			int i,len,cont;
			for(k=0;k<MNop[n];k++){
				P = MP[n][k]; len = P.count(); if(len>q) continue;
				if(!NoRepetitionCheck(Sq+(q-len),len)) continue;
				cont = 0; for(i=0;i<len;i++) if(!P.test(Sq[q-1-i])){ cont = 1; break;} if(cont) continue;
				fired = 1;
				T +=	(d->divdiffs[q-len]/d->divdiffs[q]).get_double() *
				        (beta_pow_factorial[q-len]/beta_pow_factorial[q]).get_double()/factorial[len] *
					(currD_partial[q-len]/currD) * calc_MD(n,k);
			}
#ifdef ABS_WEIGHTS
			R = std::abs(T)*currWeight.sgn()*cos(std::arg(T)+std::arg(currD));
#else
			R = std::real(currD*T)/std::real(currD); // we importance-sample Re(W_C A_C)/Re(W_C)
#endif
#else
			R = std::real(currD*T)/std::real(currD); // diagonal part
			for(k=0;k<MNop[n];k++){
				double x = rb_term_value(n,k);
				if(x != 0){ fired = 1; R += x; }
			}
#endif
			obs_fired[n] += fired;
#endif
		} else  switch(n-Nobservables){
				case 0:	R = measure_H(); break;
				case 1:	R = measure_H2(); break;
				case 2:	R = measure_Hdiag(); break;
				case 3:	R = measure_Hdiag2(); break;
				case 4:	R = measure_Hoffdiag(); break;
				case 5:	R = measure_Hoffdiag2(); break;
				case 6: R = measure_Z_magnetization(); break;
				case 7: R = measure_Z_magnetization2(); break;
		}
	}
	return R;
}

void measure(){
	double R, sgn; int i;
	currWeight = GetWeight();
#ifdef ABS_WEIGHTS
	sgn = currWeight.sgn() * cos(std::arg(currD)); // arg(W) = arg(currD) + arg(currWeight), where arg(currWeight) = either 0 or Pi
#else
	sgn = currWeight.sgn();
#endif
	meanq += q; if(maxq < q) maxq = q; in_bin_sum_sgn += sgn;
	{ double mz = (2.0*lattice.count() - N)/N; in_bin_sum_q += q; in_bin_sum_m2 += mz*mz; }
	if((measurement_step+1) % bin_length == 0){
		in_bin_sum_sgn /= bin_length; bin_mean_sgn[measurement_step/bin_length] = in_bin_sum_sgn; in_bin_sum_sgn = 0;
		bin_mean_q[measurement_step/bin_length] = in_bin_sum_q/bin_length; in_bin_sum_q = 0;
		bin_mean_m2[measurement_step/bin_length] = in_bin_sum_m2/bin_length; in_bin_sum_m2 = 0;
	}
#ifdef DEFECT
	{ // stage estimator X_g = 1[last step = g] W(prefix)/W(walk); mean of sgn*X_g over |W| is Z_{tau g}/Z_tau
		// q = 0 occurs only for tau = id (the empty walk). It has no last step, so 1[last step = g] = 0 and X_g = 0 for
		// every g (no hit). The configuration still belongs to the ensemble: it counts in sgn, q, A_g and the targets,
		// whose normalization E_tau[.] runs over all configurations. (Without this guard Sq[-1] was read.)
		int g = -1; double X = 0;
		if(q > 0){
			g = Sq[q-1];
			ExExFloat Wpre = d->divdiffs[q-1]*beta_pow_factorial[q-1]*REALW(currD_partial[q-1]);
			X = (Wpre/currWeight).get_double();
		}
		if(g >= 0) st_in_Xp[g] += sgn*X; st_in_sgn += sgn; st_in_q += q;
#ifndef STAGE_ROT
		if(g >= 0){ st_in_X[g] += sgn*X; st_in_X2[g] += X*X; st_in_hit[g] += 1; }
		{ // A_g = 1[step g is open at the endpoint z_q = P_tau z_0]: <x^g| V_g |x> != 0, with D evaluated after applying P_g
			std::bitset<N> lat0 = lattice; std::bitset<N> e = lattice ^ defect_tau;
			for(int gg=0; gg<Nop; gg++){ lattice = e ^ P_matrix[gg]; if(std::abs(calc_d(gg)) > 1e-12) st_in_A[gg] += sgn; }
			lattice = lat0;
		}
		for(i=0;i<(int)dtargets.size();i++) st_in_T[i] += sgn*dtargets[i].phase*(((~lattice) & dtargets[i].zm).count() % 2 ? -1.0 : 1.0);
#else
#ifndef ROT_MF
#define ROT_MF 3.0
#endif
		if(q == 0){ // trivial rotation orbit (Q2 = 0): the orbit average is the single-configuration value; X_g = 0
			std::bitset<N> lat0 = lattice; std::bitset<N> e = lattice ^ defect_tau;
			for(int gg=0; gg<Nop; gg++){ lattice = e ^ P_matrix[gg]; if(std::abs(calc_d(gg)) > 1e-12) st_in_A[gg] += sgn; }
			lattice = lat0;
			for(i=0;i<(int)dtargets.size();i++) st_in_T[i] += sgn*dtargets[i].phase*(((~lattice) & dtargets[i].zm).count() % 2 ? -1.0 : 1.0);
		} else
		// Rotation average (Rao-Blackwellization over the cyclic group Z_{2q} of base-point moves of the open walk).
		// States s_j, j = 0..2q-1, s_{j+1} = P_{Sq[j mod q]} s_j, s_{j+q} = P_tau s_j. Rotation k has base s_k and
		// energies e_k..e_{k+q}. For any f: E[f] = E[ sum_k W_k f_k / sum_k |W_k| ] (orbit average), applied to
		// f = sgn X_g (numerator sum_k [last op of rotation k = g, W_k != 0] W(prefix_k)), to A_g and to the targets.
		{
			int Q2 = 2*q, j, k; std::bitset<N> lat0 = lattice;
			static std::vector<std::bitset<N>> st; static std::vector<double> en, ld; static std::vector<int> nz, ng;
			static std::vector<char> opn;
			st.resize(Q2); en.resize(Q2); ld.assign(Q2,0); nz.assign(Q2,0); ng.assign(Q2,0); opn.assign((size_t)Q2*Nop,0);
			for(j=0;j<Q2;j++){
				st[j] = lattice; en[j] = CalcEnergy();
				for(int gg=0; gg<Nop; gg++){ lattice = st[j] ^ P_matrix[gg]; opn[(size_t)j*Nop+gg] = std::abs(calc_d(gg)) > 1e-12; }
				lattice = st[j] ^ P_matrix[Sq[j%q]]; // dk for the step into s_{j+1} is stored at index (j+1) mod Q2
				double dv = REALW(calc_d(Sq[j%q])); int jj = (j+1)%Q2;
				if(std::abs(dv) < 1e-12) nz[jj] = 1; else { ld[jj] = log(std::abs(dv)); ng[jj] = dv < 0; }
			}
			lattice = lat0;
			// window product of d over steps k+1..k+L (indices mod Q2): zero count, log|.| and sign
			auto dprod = [&](int k, int L, double& lg, int& z, int& sg){ lg = 0; z = 0; sg = 0;
				for(int t=1;t<=L;t++){ int jj = (k+t)%Q2; z += nz[jj]; lg += ld[jj]; sg ^= ng[jj]; } };
			ExExFloat num[Nop], den = 0, wsum = 0, Asum[Nop], Tsum_[64];
			for(int gg=0;gg<Nop;gg++){ num[gg] = 0; Asum[gg] = 0; }
			int nt = dtargets.size(); for(i=0;i<nt && i<64;i++) Tsum_[i] = 0;
			// Divided differences of g(E) = e^{-beta E} over each window, by the contour integral
			//   g[E_0..E_n] = (1/2 pi i) oint e^{-beta z} / prod_i (z - E_i) dz
			// on a circle |z - c| = rho enclosing all energies, with the M-point trapezoidal rule. The energies take few
			// distinct values a_l, so a window is a multiplicity vector m_l and sliding it changes two multiplicities.
			// Then W_k = g[e_k..e_{k+q}] * prod d, which equals the code's divdiffs[q]*beta_pow_factorial[q]*currD.
			std::vector<double> lev; std::vector<int> li(Q2);
			for(j=0;j<Q2;j++){ int f_ = -1; for(int l=0;l<(int)lev.size();l++) if(std::abs(lev[l]-en[j]) < 1e-9){ f_ = l; break; }
				if(f_ < 0){ f_ = lev.size(); lev.push_back(en[j]); } li[j] = f_; }
			int K = lev.size(); double emin = *std::min_element(lev.begin(),lev.end()), emax = *std::max_element(lev.begin(),lev.end());
			double c0 = 0.5*(emin+emax), hh = 0.5*(emax-emin), rho = std::max(q/beta, 1.5*hh + 0.5);
			int M = std::max(64, (int)ceil(ROT_MF*10*sqrt((double)q+1)));
			if(hh > 0) M = std::max(M, (int)ceil(40.0/log(rho/hh)));
			M = std::min(M, 4096);
			static std::vector<std::complex<double>> Lg, Sj, zj;
			Lg.resize((size_t)M*K); Sj.resize(M); zj.resize(M);
			for(int m=0;m<M;m++){ std::complex<double> u = std::polar(rho, 2*M_PI*(m+0.5)/M); zj[m] = c0 + u;
				for(int l=0;l<K;l++) Lg[(size_t)m*K+l] = std::log(zj[m]-lev[l]);
				Sj[m] = -beta*zj[m] + std::log(u/(double)M); } // (1/M) sum F(z_m) (z_m - c)
			for(j=0;j<q;j++){ int l = li[j]; for(int m=0;m<M;m++) Sj[m] -= Lg[(size_t)m*K+l]; } // window e_0 .. e_{q-1}
			auto contour = [&](int lextra)->ExExFloat{ // value of the integral for the current window, plus level lextra if >= 0
				double smax = -1e300; for(int m=0;m<M;m++){ double r = Sj[m].real() - (lextra>=0 ? Lg[(size_t)m*K+lextra].real() : 0); if(r > smax) smax = r; }
				double acc = 0; for(int m=0;m<M;m++){ std::complex<double> t = Sj[m] - (lextra>=0 ? Lg[(size_t)m*K+lextra] : 0.0) - smax; acc += std::exp(t).real(); }
				ExExFloat r; r.init_expmu(smax); return r*acc; };
			double lgP, lgW; int zP, zW, sP, sW;
			dprod(0, q-1, lgP, zP, sP); dprod(0, q, lgW, zW, sW);  // running sums, updated incrementally below
			for(k=0;k<Q2;k++){
				int lnew = li[(k+q)%Q2];
				if(zW == 0){
					ExExFloat DDp = contour(-1), DDw = contour(lnew);
					ExExFloat eW; eW.init_expmu(lgW); ExExFloat Wk = DDw*eW; if(sW) Wk = Wk*(-1.0);
					ExExFloat aWk = Wk; if(aWk.sgn() < 0) aWk = aWk*(-1.0);
					if(k == 0){ double r0 = (Wk/currWeight).get_double(); if(std::abs(r0-1) > st_rot_maxerr) st_rot_maxerr = std::abs(r0-1); } // check against the full weight
					den += aWk; wsum += Wk;
					int glast = Sq[(k+q-1)%q];
					if(zP == 0){ ExExFloat eP; eP.init_expmu(lgP); ExExFloat Pk = DDp*eP; if(sP) Pk = Pk*(-1.0); num[glast] += Pk; }
					int ie = (k+q)%Q2;
					for(int gg=0;gg<Nop;gg++) if(opn[(size_t)ie*Nop+gg]) Asum[gg] += Wk;
					for(i=0;i<nt && i<64;i++){ double c = dtargets[i].phase*(((~st[k]) & dtargets[i].zm).count() % 2 ? -1.0 : 1.0); Tsum_[i] += Wk*c; }
				}
				if(k+1 < Q2){ // slide: remove e_k, add e_{k+q}
					int lo = li[k]; for(int m=0;m<M;m++) Sj[m] += Lg[(size_t)m*K+lo] - Lg[(size_t)m*K+lnew];
					int a = (k+1)%Q2, bP = (k+q)%Q2, bW = (k+q+1)%Q2;
					zP += nz[bP] - nz[a]; lgP += ld[bP] - ld[a]; sP ^= ng[bP] ^ ng[a];
					zW += nz[bW] - nz[a]; lgW += ld[bW] - ld[a]; sW ^= ng[bW] ^ ng[a];
				}
			}
			for(int gg=0;gg<Nop;gg++){
				double xg = (num[gg]/den).get_double();
				st_in_X[gg] += xg; st_in_X2[gg] += xg*xg; if(xg != 0) st_in_hit[gg] += 1;
				st_in_A[gg] += (Asum[gg]/den).get_double();
			}
			for(i=0;i<nt && i<64;i++) st_in_T[i] += (Tsum_[i]/den).get_double();
		}
#endif
		if((measurement_step+1) % bin_length == 0){
			std::vector<double> row; row.push_back(st_in_sgn/bin_length); row.push_back(st_in_q/bin_length);
			for(i=0;i<Nop;i++) row.push_back(st_in_X[i]/bin_length);
			for(i=0;i<Nop;i++) row.push_back(st_in_X2[i]/bin_length);
			for(i=0;i<Nop;i++) row.push_back(st_in_hit[i]/bin_length);
			for(i=0;i<Nop;i++) row.push_back(st_in_A[i]/bin_length);
			for(i=0;i<(int)dtargets.size();i++) row.push_back(st_in_T[i]/bin_length);
			for(i=0;i<Nop;i++) row.push_back(st_in_Xp[i]/bin_length);
			row.push_back(st_rot_maxerr);
			st_rows.push_back(row); st_in_sgn = st_in_q = 0;
			for(i=0;i<Nop;i++) st_in_X[i] = st_in_X2[i] = st_in_hit[i] = st_in_A[i] = st_in_Xp[i] = 0;
			for(i=0;i<(int)dtargets.size();i++) st_in_T[i] = 0;
		}
	}
	return;
#endif
	for(i=0;i<N_all_observables;i++){
		R = measure_observable(i); in_bin_sum[i] += R*sgn;
		if((measurement_step+1) % bin_length == 0){
			in_bin_sum[i] /= bin_length; bin_mean[i][measurement_step/bin_length] = in_bin_sum[i]; in_bin_sum[i] = 0;
		}
	}
}

double mean_O[N_all_observables], stdev_O[N_all_observables], mean_O_backup[N_all_observables];

const int N_derived_observables = 2;  // we define number of derived observables

std::string name_of_derived_observable(int n){ // we define names of derived observables
	std::string s;
	switch(n){
		case 0 : s = "specific heat"; break;
		case 1 : s = "magnetic susceptibility"; break;
	}
	return s;
}

int valid_derived_observable(int n){ // we define which observables are needed for each derived observable
	int r = 0;
	switch(n){
		case 0: r = valid_observable[Nobservables+0] && valid_observable[Nobservables+1]; break;
		case 1: r = valid_observable[Nobservables+6] && valid_observable[Nobservables+7]; break;
	}
	return r;
}

double compute_derived_observable(int n){ // we compute the derived observables
	double R = 0;
	switch(n){
		case 0 : R = beta*beta*(mean_O[Nobservables+1] - mean_O[Nobservables+0]*mean_O[Nobservables+0]); break;
		case 1 : R = beta*(mean_O[Nobservables+7] - mean_O[Nobservables+6]*mean_O[Nobservables+6]); break;
	}
	return R;
}

// Time bins may still be correlated. For a smooth statistic, ordered
// leave-one-out estimates are proportional (after centering) to the bin
// influences. Estimate the variance multiplier with Geyer's initial monotone
// sequence of paired autocovariances. Keep the independent-bin floor and
// require a resolved positive first lag before inflating an error. Very few
// bins, or a chain stuck in one sector, still require independent runs.
inline double bin_error_factor(const double* x, int n) {
    if (n < 16) return 1.0;
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += x[i] - x[0];
    mean = x[0] + mean / n;
    auto cov = [&](int lag) {
        double c = 0;
        for (int i = lag; i < n; ++i) c += (x[i] - mean) * (x[i-lag] - mean);
        return c;
    };
    const double c0 = cov(0), c1 = cov(1);
    if (!(c0 > 0 && c1 > 1.96 * c0 / std::sqrt(double(n)))) return 1.0;
    double pair = c0 + c1, sum = pair;
    for (int lag = 2; lag + 1 <= n / 4; lag += 2) {
        const double next = cov(lag) + cov(lag + 1);
        if (next <= 0) break;
        if (next < pair) pair = next;
        sum += pair;
    }
    return std::sqrt(2 * sum / c0 - 1);
}

// Center numerator and sign together. This form is finite at zero mean
// numerator and leaves the point estimator's bias correction unchanged.
inline double ratio_bin_error(const double* num, const double* sign,
                              double num_mean, double sign_mean) {
    std::vector<double> residual(Nbins);
    double ss = 0;
    for (int i = 0; i < Nbins; ++i) {
        residual[i] = (num[i] - num_mean / sign_mean * sign[i]) / sign_mean;
        ss += residual[i] * residual[i];
    }
    return std::sqrt(ss / Nbins / (Nbins - 1)) * bin_error_factor(residual.data(), Nbins);
}
