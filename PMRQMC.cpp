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

#include"mainQMC.hpp"
#ifndef CHECKPOINT_SECONDS
#define CHECKPOINT_SECONDS 600   // periodic checkpoint (CPU seconds) when SAVE_UNFINISHED_CALCULATION is on
#endif

double get_cpu_time(){ return (double)clock() / CLOCKS_PER_SEC;}
void signalHandler(int signum){	if(save_data_flag==0) save_data_flag = 1; }

int main(int argc, char* argv[]){
#ifdef SAVE_UNFINISHED_CALCULATION
	signal(SIGTERM,signalHandler);
#endif
	if(steps < Nbins*stepsPerMeasurement){
		std::cout << "Error: steps cannot be smaller than Nbins*stepsPerMeasurement." << std::endl;
		exit(1);
	}
	if(N == 0){
		std::cout << "Error: no particles found. At least one particle must be described by the Hamiltonian." << std::endl;
		exit(1);
	}
	start_time = get_cpu_time(); int i,j,k,o=0;
	if(argc > 1){
		mpi_rank = std::stoi(argv[1]); mpi_size = mpi_rank + 1;
	} else if(const char* task_id_env = std::getenv("SLURM_ARRAY_TASK_ID")){
		mpi_rank = std::stoi(task_id_env); mpi_size = mpi_rank + 1;
	}
	divdiff_init(); divdiff dd(q+4,500); divdiff ddfs(q+4,500); divdiff dd1(q+4,500); divdiff dd2(q+4,500); 
	d=&dd; dfs=&ddfs; ds1=&dd1; ds2=&dd2;
#ifdef DEFECT
	divdiff ddrot(q+4,500); drot=&ddrot;
#endif
	init_rng();
	if(check_QMC_data()){
		load_QMC_data();
#ifdef DEFECT
		defect_read(); // the defect must be known before init_basic() recomputes the weight (GetEnergies undoes P_tau)
#endif
		init_basic();
#ifdef DEFECT
		stage_load();
#endif
	} else{
		init();	std::cout << "RNG seed = " << rng_seed << std::endl;
#ifdef READ_INIT_CONFIG
#ifndef INIT_REPEAT
#define INIT_REPEAT 1
#endif
		if(read_config("init_config.txt", INIT_REPEAT)){ currWeight = GetWeight(); std::cout << "Initial configuration read from init_config.txt, q = " << q << ", repeated " << INIT_REPEAT << " times" << std::endl; }
		else { std::cout << "Error: could not read init_config.txt" << std::endl; exit(1); }
#endif
#ifdef DEFECT
		defect_read();
		if(defect_insert()) std::cout << "Defect word inserted, q = " << q << std::endl; else { std::cout << "Error: could not insert the defect word" << std::endl; exit(1); }
#endif
	}
	std::cout << "Parameters: beta = " << beta << ", Tsteps = " << Tsteps << ", steps = " << steps << std::endl;
#if defined(MEASURE_CUSTOM_OBSERVABLES) && !defined(PUBLIC_ESTIMATOR)
	rb_init(); std::cout << "Estimator: word-marginalized (window length = minimal word length)" << std::endl;
	for(i=0;i<Nobservables;i++) for(j=0;j<(int)rb_terms[i].size();j++)
		for(int l=0;l<(int)rb_terms[i][j].lev.size();l++) std::cout << "  " << Mnames[i] << " term " << j << ": L = " << rb_terms[i][j].lev[l].L << ", words = " << rb_terms[i][j].lev[l].nwords << std::endl;
#else
	std::cout << "Estimator: public PMRQMC v1.0 single-word estimator" << std::endl;
#endif
	if(TstepsFinished){
		if(step>0 && step<stepsPerMeasurement && measurement_step<measurements){
			for(;step<stepsPerMeasurement;step++) update(); measure(); measurement_step++;
		}
	} else{
		{ double lc = get_cpu_time();
		  for(;step<Tsteps;step++){ update();
#ifdef SAVE_UNFINISHED_CALCULATION
			if(get_cpu_time() - lc > CHECKPOINT_SECONDS){ step++; save_QMC_data(0); step--; lc = get_cpu_time(); }
#endif
		  } }
		TstepsFinished = 1; step = 0;
	}
	double last_ckpt = get_cpu_time();
	for(;measurement_step<measurements;measurement_step++){
		for(step=0;step<stepsPerMeasurement;step++) update(); measure();
#ifdef SAVE_UNFINISHED_CALCULATION
		if(get_cpu_time() - last_ckpt > CHECKPOINT_SECONDS){ measurement_step++; step = 0; save_QMC_data(0); measurement_step--; last_ckpt = get_cpu_time(); }
#endif
	}
#ifdef SAVE_COMPLETED_CALCULATION
	save_QMC_data(0);
#endif
	double Rsum[N_all_observables] = {0}; double sgn_mean = 0;
	double over_bins_sum[N_all_observables] = {0}; double sgn_variance = 0;
	double over_bins_sum_cov[N_all_observables] = {0};
	for(i=0;i<Nbins;i++) sgn_mean += bin_mean_sgn[i]; sgn_mean /= Nbins;
	for(i=0;i<Nbins;i++) sgn_variance += (bin_mean_sgn[i] - sgn_mean)*(bin_mean_sgn[i] - sgn_mean); sgn_variance /= (Nbins*(Nbins-1));
	std::cout << std::setprecision(9);
	std::cout << "mean(sgn(W)) = " << sgn_mean << std::endl;
	std::cout << "std.dev.(sgn(W)) = " << sqrt(sgn_variance) * bin_error_factor(bin_mean_sgn,Nbins) << std::endl;
#ifdef TIMED_BLOCK
	timed_block_report();
#endif
#ifdef FLIP_CLUSTER
	flip_cluster_report();
#endif
	if(qmax_achieved) std::cout << std::endl << "Warning: qmax = " << qmax << " was achieved. The results may be incorrect. The qmax parameter should be increased." << std::endl;
	for(i=0;i<Ncycles;i++) if(!cycles_used[i]) std::cout << "Warning: cycle No. " << i << " of length " << cycle_len[i] << " was not used" << std::endl;
	std::cout << "mean(q) = " << meanq / measurements << std::endl;
	std::cout << "max(q) = "<< maxq << std::endl;
	for(k=0;k<N_all_observables;k++) if(valid_observable[k]){
		std::cout << "Observable #" << ++o << ": "<< name_of_observable(k) << std::endl;
		for(i=0;i<Nbins;i++) Rsum[k] += bin_mean[k][i]; Rsum[k] /= Nbins;
		for(i=0;i<Nbins;i++) over_bins_sum[k] += (bin_mean[k][i] - Rsum[k])*(bin_mean[k][i] - Rsum[k]); over_bins_sum[k] /= (Nbins*(Nbins-1));
		for(i=0;i<Nbins;i++) over_bins_sum_cov[k] += (bin_mean[k][i] - Rsum[k])*(bin_mean_sgn[i] - sgn_mean); over_bins_sum_cov[k] /= (Nbins*(Nbins-1));
		mean_O[k] = Rsum[k]/sgn_mean*(1 + sgn_variance/sgn_mean/sgn_mean) - over_bins_sum_cov[k]/sgn_mean/sgn_mean;
		stdev_O[k] = ratio_bin_error(bin_mean[k],bin_mean_sgn,Rsum[k],sgn_mean);
		std::cout << "mean(O) = " << mean_O[k] << std::endl;
		std::cout << "std.dev.(O) = " << stdev_O[k] << std::endl;
#ifdef MEASURE_CUSTOM_OBSERVABLES
		if(k < Nobservables) std::cout << "fired = " << obs_fired[k] << std::endl;
#endif
	}
#ifdef DEFECT
	{ std::ofstream fs("stage_bins.txt"); fs << std::setprecision(17) << "sgn q";
	  for(k=0;k<Nop;k++) fs << " X" << k; for(k=0;k<Nop;k++) fs << " X2_" << k; for(k=0;k<Nop;k++) fs << " hit" << k; for(k=0;k<Nop;k++) fs << " A" << k;
	  for(k=0;k<(int)dtargets.size();k++) fs << " " << dtargets[k].name; for(k=0;k<Nop;k++) fs << " Xp" << k; fs << " rotchk" << std::endl;
	  for(auto& r : st_rows){ for(k=0;k<(int)r.size();k++) fs << (k ? " " : "") << r[k]; fs << std::endl; }
	}
#endif
	{ // per-bin means of the sign and of every observable, for jackknife analysis of derived quantities
		char fname[100]; if(mpi_size>0) sprintf(fname,"bins_%d.txt",mpi_rank); else sprintf(fname,"bins.txt");
		std::ofstream fb(fname); fb << std::setprecision(17) << "sgn q m2";
		for(k=0;k<N_all_observables;k++) if(valid_observable[k]) fb << " " << name_of_observable(k);
		fb << std::endl;
		for(i=0;i<Nbins;i++){ fb << bin_mean_sgn[i] << " " << bin_mean_q[i] << " " << bin_mean_m2[i]; for(k=0;k<N_all_observables;k++) if(valid_observable[k]) fb << " " << bin_mean[k][i]; fb << std::endl; }
	}
	double mean_derived_O[N_derived_observables], stdev_derived_O[N_derived_observables], jackknife_O[N_derived_observables], jackknife_sum[N_derived_observables], sgn_meanJ, sgn_varianceJ;
	for(o=0;o<N_derived_observables;o++) if(valid_derived_observable(o)){
		mean_derived_O[o] = compute_derived_observable(o); jackknife_sum[o] = 0;
	}
	std::vector<std::vector<double>> omitted(N_derived_observables);
	for(j=0;j<Nbins;j++){
		sgn_meanJ = sgn_varianceJ = 0;
		for(i=0;i<Nbins;i++) if(i!=j) sgn_meanJ += bin_mean_sgn[i]; sgn_meanJ /= (Nbins-1);
		for(i=0;i<Nbins;i++) if(i!=j) sgn_varianceJ += (bin_mean_sgn[i] - sgn_meanJ)*(bin_mean_sgn[i] - sgn_meanJ); sgn_varianceJ /= ((Nbins-1)*(Nbins-2));
		for(k=0;k<N_all_observables;k++) if(valid_observable[k]){
			Rsum[k] = over_bins_sum_cov[k] = 0;
			for(i=0;i<Nbins;i++) if(i!=j) Rsum[k] += bin_mean[k][i]; Rsum[k] /= (Nbins-1);
			for(i=0;i<Nbins;i++) if(i!=j) over_bins_sum_cov[k] += (bin_mean[k][i] - Rsum[k])*(bin_mean_sgn[i] - sgn_meanJ); over_bins_sum_cov[k] /= ((Nbins-1)*(Nbins-2));
			mean_O[k] = Rsum[k]/sgn_meanJ*(1 + sgn_varianceJ/sgn_meanJ/sgn_meanJ) - over_bins_sum_cov[k]/sgn_meanJ/sgn_meanJ;
		}
		for(o=0;o<N_derived_observables;o++) if(valid_derived_observable(o)){
			jackknife_O[o] = compute_derived_observable(o);
			omitted[o].push_back(jackknife_O[o]);
			jackknife_sum[o] += (jackknife_O[o] - mean_derived_O[o])*(jackknife_O[o] - mean_derived_O[o]);
		}
	}
	for(o=0;o<N_derived_observables;o++) if(valid_derived_observable(o)) stdev_derived_O[o] = sqrt(jackknife_sum[o]*(Nbins-1)/Nbins) * bin_error_factor(omitted[o].data(),Nbins);
	for(o=0;o<N_derived_observables;o++) if(valid_derived_observable(o)){
		std::cout << "Derived observable: " << name_of_derived_observable(o) << std::endl;
		std::cout << "mean(O) = " << mean_derived_O[o] << std::endl;
		std::cout << "std.dev.(O) = " << stdev_derived_O[o] << std::endl;
	}
	write_config(mpi_size>0 ? ("final_config_" + std::to_string(mpi_rank) + ".txt").c_str() : "final_config.txt");
	divdiff_clear_up();
	std::cout << "wall-clock cpu time = " << get_cpu_time()-start_time << " seconds" << std::endl;
	return 0;
}
