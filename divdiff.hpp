//
// These routines are introduced in the paper:
// L. Gupta, L. Barash, I. Hen, Calculating the divided differences of the exponential function by addition and removal of inputs, Computer Physics Communications 254, 107385 (2020)
//
// This program is licensed under a Creative Commons Attribution 4.0 International License:
// http://creativecommons.org/licenses/by/4.0/
//

#include<vector>
#include<algorithm>
#include<cstdint>
#include<limits>
#include<cfenv>
#include<cfloat>
#include<cstring>
#include<random>
#include<stdio.h>
#include<string.h>
#include<math.h>

double* invPowersOf2 {NULL};
const int maxexp = 100000;
const int extralen = 10;

template <typename T> T min (T a, T b) { return (b>=a)?a:b;}
template <typename T> T max (T a, T b) { return (b>=a)?b:a;}

class ExExFloat{
private:
	double mantissa;
	int exponent;

    // The scalar path also covers non-binary64 and mixed-endian machines.
    static std::uint64_t bits(double x) {
        std::uint64_t u = 0;
        if (sizeof(u) == sizeof(x)) memcpy(&u, &x, sizeof u);
        return u;
    }
    static double number(std::uint64_t u) {
        double x = 0;
        if (sizeof(u) == sizeof(x)) memcpy(&x, &u, sizeof x);
        return x;
    }
    static bool binary64() {
        return std::numeric_limits<double>::is_iec559 &&
               std::numeric_limits<double>::digits == 53 &&
               bits(1.0) == 0x3ff0000000000000ULL;
    }

public:
    // Requires ordinary binary64 round-to-nearest arithmetic, as in the
    // reference builds. Do not enable reassociation or fast-math.
    // Same operation order as the scalar recurrence. Products are rounded
    // before alignment. Change units by an exact power of two so that the
    // successive additions can share one exponent, including cancellations.
    static ExExFloat dot(ExExFloat *a, ExExFloat *b, int n) {
        ExExFloat result = a[0] * b[n];
        int j = 1;
#if !defined(PMR_REFERENCE_DD) && !defined(PMR_SCALAR_DOT) && !defined(__FAST_MATH__) && FLT_EVAL_METHOD == 0
        if (n >= 8 && binary64() && std::fegetround() == FE_TONEAREST) {
            while (j <= n) {
                // Later terms usually grow. Leave more range above the start.
                const long long scale = (long long)result.exponent + 450;
                double sum = result.mantissa * number((1023ULL-450) << 52); // 2^-450
                const int first = j;
                for (; j <= n; ++j) {
                    const auto &x = a[j];
                    const auto &y = b[n-j];
                    const long long shift = (long long)x.exponent + y.exponent - scale;
                    const auto u = bits(x.mantissa * y.mantissa);
                    const unsigned field = unsigned(u >> 52) & 2047u;
                    // Nonzero normalized products lie in [1/4,1]. With
                    // these bounds every summand is an integer multiple
                    // of 2^-954 and even INT_MAX terms cannot overflow.
                    if (field < 1021 || field > 1023 || shift < -900 || shift > 900)
                        break;
                    sum += number(u + (std::uint64_t(shift) << 52));
                }
                if (j != first) {
                    if (sum == 0.0) { j = first; break; } // preserve the zero exponent
                    int e;
                    const double fraction = frexp(sum, &e);
                    if (scale + e < std::numeric_limits<int>::min() ||
                        scale + e > std::numeric_limits<int>::max()) { j = first; break; }
                    result.mantissa = fraction;
                    result.exponent = int(scale + e);
                }
                if (j <= n) {
                    result += a[j] * b[n-j];
                    ++j;
                }
            }
        }
#endif
        for (; j <= n; ++j) result += a[j] * b[n-j];
        return result;
    }
	ExExFloat() : mantissa(0.5), exponent(1) {}
	ExExFloat(double obj) : mantissa(obj), exponent(0) { normalize(); }
	ExExFloat(ExExFloat const &obj) : mantissa(obj.mantissa), exponent(obj.exponent) {}
	void normalize(){ int tmp; mantissa = frexp(mantissa,&tmp); exponent += tmp;}
	void init_expmu(double mu){ double e = mu*1.4426950408889634; exponent = ceil(e); mantissa = pow(2.,e - ceil(e)); }
	void print(){
		double exp10, m;
		exp10 = (exponent*0.30102999566398114);
		m = mantissa*pow(10,exp10 - floor(exp10)); 
		exp10 = floor(exp10); if(fabs(m)<1){ exp10--; m*=10; }
		if((exp10<99)&&(exp10>-99)) printf("%.17f",get_double()); else printf("%.17fe%.0f",m,exp10);
	}
	ExExFloat operator =(ExExFloat const &obj){ mantissa = obj.mantissa; exponent = obj.exponent;	return *this;}
	ExExFloat operator =(double const &obj){ mantissa = obj; exponent = 0; normalize(); return *this;}
	ExExFloat operator +(ExExFloat const &obj){
		ExExFloat res;
		if(obj.exponent >= exponent){
			if(obj.mantissa == 0.0){
				res.mantissa = mantissa; res.exponent = exponent; res.normalize();
			} else{
				res.mantissa = obj.mantissa + mantissa*invPowersOf2[obj.exponent - exponent];
				res.exponent = obj.exponent; res.normalize();
			}
		} else{
			if(mantissa == 0.0){
				res.mantissa = obj.mantissa; res.exponent = obj.exponent; res.normalize();
			} else{
				res.mantissa = mantissa + obj.mantissa*invPowersOf2[exponent - obj.exponent];
				res.exponent = exponent; res.normalize();
			}
		}
		return res;
	}
	ExExFloat operator -(ExExFloat const &obj){
		ExExFloat res;
		if(obj.exponent >= exponent){
			if(obj.mantissa == 0.0){
				res.mantissa = mantissa; res.exponent = exponent; res.normalize();
			} else{
				res.mantissa = mantissa*invPowersOf2[obj.exponent - exponent] - obj.mantissa;
				res.exponent = obj.exponent; res.normalize();
			}
		} else{
			if(mantissa == 0.0){
				res.mantissa = -obj.mantissa; res.exponent = obj.exponent; res.normalize();
			} else{
				res.mantissa = mantissa - obj.mantissa*invPowersOf2[exponent - obj.exponent];
				res.exponent = exponent; res.normalize();
			}
		}
		return res;
	}
	ExExFloat operator +=(ExExFloat const &obj){
		if(obj.exponent >= exponent){
			if(obj.mantissa == 0.0){
				normalize();
			} else{
				mantissa = obj.mantissa + mantissa*invPowersOf2[obj.exponent - exponent];
				exponent = obj.exponent; normalize();
			}
		} else{
			if(mantissa == 0.0){
				mantissa = obj.mantissa; exponent = obj.exponent; normalize();
			} else{
				mantissa = mantissa + obj.mantissa*invPowersOf2[exponent - obj.exponent];
				normalize();
			}
		}
		return *this;
	}
	ExExFloat operator -=(ExExFloat const &obj){
		if(obj.exponent >= exponent){
			if(obj.mantissa == 0.0){
				normalize();
			} else{
				mantissa = mantissa*invPowersOf2[obj.exponent - exponent] - obj.mantissa;
				exponent = obj.exponent; normalize();
			}
		} else{
			if(mantissa == 0.0){
				mantissa = -obj.mantissa; exponent = obj.exponent; normalize();
			} else{
				mantissa = mantissa - obj.mantissa*invPowersOf2[exponent - obj.exponent];
				normalize();
			}
		}
		return *this;
	}
	ExExFloat operator *(ExExFloat const &obj){
		ExExFloat res;	res.mantissa = mantissa * obj.mantissa;	res.exponent = exponent + obj.exponent;
		res.normalize(); return res;
	}
	ExExFloat operator /(ExExFloat const &obj){
		ExExFloat res;	res.mantissa = mantissa / obj.mantissa;
		res.exponent = exponent - obj.exponent;	res.normalize(); return res;
	}
	ExExFloat operator *(double const &obj){ ExExFloat res; res.mantissa = mantissa * obj; res.exponent = exponent; res.normalize(); return res; }
	ExExFloat operator /(double const &obj){ ExExFloat res; res.mantissa = mantissa / obj; res.exponent = exponent; res.normalize(); return res; }
	ExExFloat operator *=(ExExFloat const &obj){ mantissa *= obj.mantissa; exponent += obj.exponent; normalize(); return *this;}
	ExExFloat operator /=(ExExFloat const &obj){ mantissa /= obj.mantissa; exponent -= obj.exponent; normalize(); return *this;}
	ExExFloat operator *=(double const &obj){ mantissa *= obj; normalize(); return *this;}
	ExExFloat operator /=(double const &obj){ mantissa /= obj; normalize(); return *this;}
	friend ExExFloat operator *(double lhs, const ExExFloat& rhs){
		ExExFloat res; res.mantissa = rhs.mantissa * lhs; res.exponent = rhs.exponent; res.normalize(); return res;
	}
	friend ExExFloat operator /(double lhs, const ExExFloat& rhs){
		ExExFloat res; res.mantissa = lhs / rhs.mantissa; res.exponent = -rhs.exponent; res.normalize(); return res;
	}
	int operator >=(double const &r){ // important restriction: it is assumed here that both values of mantissa are not negative
		if(r == 0) return (mantissa >= 0);
		else{
			ExExFloat R; R = r;
			if(exponent > R.exponent ) return 1;
			else if((exponent == R.exponent)&&(mantissa >= R.mantissa)) return 1;
			else return 0;
		}
	}
	int operator >=(ExExFloat const &r){ // important restriction: it is assumed here that both values of mantissa are not negative
		if(r.mantissa == 0) return (mantissa >= 0);
		else{
			if(exponent > r.exponent ) return 1;
			else if((exponent == r.exponent)&&(mantissa >= r.mantissa)) return 1;
			else return 0;
		}
	}
	double get_double(){ return ldexp(mantissa,exponent);}
	int sgn(){ return (mantissa > 0.0) - (mantissa < 0.0);}
	ExExFloat abs(){ExExFloat res; res.mantissa = fabs(mantissa); res.exponent = exponent; return res;}
	ExExFloat SqRt(){ ExExFloat res;
		if(exponent%2 == 0){ res.mantissa = sqrt(mantissa); res.exponent = exponent/2;} 
		else{ res.mantissa = sqrt(2*mantissa); res.exponent = (exponent-1)/2;}
		res.normalize(); return res;
	}
};

void divdiff_init(){
	invPowersOf2 = new double[maxexp];
	double curr=1; for(int i=0;i<maxexp;i++){ invPowersOf2[i] = curr; curr/=2; }
}

void divdiff_clear_up(){ delete[] invPowersOf2; }

class divdiff{

protected:

// A snapshot is valid only for a fresh, ordered build with the same
// allocation length. Incremental removals may leave different rounding
// even at identical nodes. Never take a snapshot after such edits.
struct Snapshot {
    int capacity = 0, levels = 0;
    double center = 0;
    ExExFloat factor;
    std::vector<double> nodes;
    std::vector<ExExFloat> aux, values, rows;
} saved;
#if !defined(PMR_NO_DD_PREFIX)
// Extra active payload is bounded to four 1 MiB checkpoints per evaluator.
Snapshot prefixes[4];
#endif

double *z2;
ExExFloat *h, *ddd;
int s, maxlen = 10001, smax = 500; 
double mu; ExExFloat expmu;

double mean(double* z, int n){
	double sum=0; int i;
	for(i=0;i<n;i++) sum+=z[i];
	return sum/n;
}

double maxAbsDiff(double* z, int len){
	double zmax = z[0], zmin = z[0]; int i;
	for(i=1;i<len;i++) { zmin = min(zmin,z[i]); zmax = max(zmax,z[i]);}
	return fabs(zmax-zmin);
}

public:

double *z;
ExExFloat *divdiffs;
int CurrentLength;

long long int getsize(){
	long long int sum=0;
	sum += sizeof(double)*maxlen;
	sum += 2*sizeof(ExExFloat)*(maxlen+extralen+1);
	sum += sizeof(ExExFloat)*maxlen*smax;
	sum += 2*sizeof(double*)+3*sizeof(ExExFloat*)+4*sizeof(int)+sizeof(double)+sizeof(ExExFloat);
	return sum;
}

divdiff(int maxlen_, int smax_){ // constructor
	maxlen = maxlen_; smax = smax_; AllocateMem();
	if(invPowersOf2==NULL){
		printf("Error: invPowersOf2 has not been initialized\n");
		exit(EXIT_FAILURE);
	}
}

divdiff(const divdiff& other){ // copy constructor
	maxlen=other.maxlen; smax=other.smax; AllocateMem();
	CurrentLength=other.CurrentLength; s=other.s; mu=other.mu; expmu=other.expmu;
	memcpy(z,other.z,maxlen*sizeof(double));
	memcpy(h,other.h,(maxlen+extralen+1)*sizeof(ExExFloat));
	memcpy(divdiffs,other.divdiffs,(maxlen+extralen+1)*sizeof(ExExFloat));
	memcpy(ddd,other.ddd,maxlen*smax*sizeof(ExExFloat));
}

divdiff& operator=(const divdiff& other){ // copy assignment operator
	FreeMem();
	maxlen=other.maxlen; smax=other.smax; AllocateMem();
	CurrentLength=other.CurrentLength; s=other.s; mu=other.mu; expmu=other.expmu;
	memcpy(z,other.z,maxlen*sizeof(double));
	memcpy(h,other.h,(maxlen+extralen+1)*sizeof(ExExFloat));
	memcpy(divdiffs,other.divdiffs,(maxlen+extralen+1)*sizeof(ExExFloat));
	memcpy(ddd,other.ddd,maxlen*smax*sizeof(ExExFloat));
	return *this;
}

~divdiff(){ // destructor
	FreeMem();
}

void AllocateMem(){
	saved.nodes.clear();
#if !defined(PMR_NO_DD_PREFIX)
    for (auto& slot : prefixes) slot.nodes.clear();
#endif
	z = new double[maxlen]; h = new ExExFloat[maxlen+extralen+1];
	divdiffs = new ExExFloat[maxlen+extralen+1]; ddd = new ExExFloat[maxlen*smax];
	CurrentLength = 0; s = 1;
}

void FreeMem(){
	delete[] z; delete[] h; delete[] divdiffs; delete[] ddd;
}

void PrintList(ExExFloat* list, int len, const char* namelist){
	int i;
	printf("%s={",namelist);
	for(i=0;i<len;i++){
		list[i].print();
		if(i<len-1) printf(",");
	}
	printf("};\n");
}

void PrintList(double* list, int len, const char* namelist){
	int i;
	printf("%s={",namelist);
	for(i=0;i<len;i++){
		printf("%.17g",list[i]);
		if(i<len-1) printf(",");
	}
	printf("};\n");
}

void PrintList(int* list, int len, const char* namelist){
	int i;
	printf("%s={",namelist);
	for(i=0;i<len;i++){
		printf("%d",list[i]);
		if(i<len-1) printf(",");
	}
	printf("};\n");
}

void PrintList(std::vector<int> list, const char* namelist){
	int i; int len = list.size();
	printf("%s={",namelist);
	for(i=0;i<len;i++){
		printf("%d",list[i]);
		if(i<len-1) printf(",");
	}
	printf("};\n");
}

void Backupz(int len){ z2 = new double[len]; memcpy(z2,z,len*sizeof(double));}
void Restorez(int len){ memcpy(z,z2,len*sizeof(double)); delete[] z2;}

int s_changed(){
	return fabs(z[CurrentLength-1]-mu)/3.5 > s;
}

protected:
void restore_fresh(const Snapshot& hit) {
    const int len = int(hit.nodes.size());
    CurrentLength = len;
    s = hit.levels;
    mu = hit.center;
    expmu = hit.factor;
    std::copy(hit.nodes.begin(), hit.nodes.end(), z);
    std::copy(hit.aux.begin(), hit.aux.end(), h);
    std::copy(hit.values.begin(), hit.values.end(), divdiffs);
    for (int k = 0; k < s-1; ++k)
        std::copy_n(hit.rows.data()+k*len, len, ddd+k*maxlen);
}

public:
// Reproduce a reset followed by AddElement(scale * inputs[i]) in order.
void Rebuild(const double *inputs, int count, double scale) {
    CurrentLength = 0;
#if !defined(PMR_REFERENCE_DD) && !defined(PMR_NO_DD_CACHE) && !defined(__FAST_MATH__)
    const bool cacheable = std::fegetround() == FE_TONEAREST;
    const int capacity = maxlen;
    auto remember = [&](Snapshot& slot, int length, size_t budget) {
        const size_t aux_size = size_t(maxlen) + extralen + 1;
        if (!cacheable || capacity != maxlen || length < 16 || s < 1 || s > smax ||
            aux_size > budget/sizeof(ExExFloat) ||
            size_t(length) > budget/sizeof(ExExFloat)/size_t(s)) return;
        const size_t row_size = size_t(s-1) * length;
        if ((aux_size + length + row_size)*sizeof(ExExFloat) +
                size_t(length)*sizeof(double) > budget) return;
        // Publish the key last, so an allocation failure leaves a miss.
        slot.nodes.clear();
        slot.capacity = maxlen;
        slot.levels = s;
        slot.center = mu;
        slot.factor = expmu;
        slot.aux.assign(h, h+aux_size);
        slot.values.assign(divdiffs, divdiffs+length);
        slot.rows.resize(row_size);
        for (int k = 0; k < s-1; ++k)
            std::copy_n(ddd+k*maxlen, length, slot.rows.data()+k*length);
        slot.nodes.assign(z, z+length);
    };
    // Compare rounded input bits before touching any live recurrence state.
    auto matches = [&](const Snapshot& slot) {
        const int len = int(slot.nodes.size());
        if (!cacheable || !len || len > count || slot.capacity != maxlen ||
            slot.levels > smax) return false;
        for (int i = 0; i < len; ++i) {
            const double node = scale * inputs[i];
            if (memcmp(&node, &slot.nodes[i], sizeof node) != 0) return false;
        }
        return true;
    };
    const Snapshot* best = matches(saved) ? &saved : nullptr;
#if !defined(PMR_NO_DD_PREFIX)
    // Inspect only checkpoints longer than an already verified match.
    if (!best || int(best->nodes.size()) < count) {
        for (int k = 3; k >= 0; --k) {
            if (best && (16 << k) <= int(best->nodes.size())) break;
            if (matches(prefixes[k])) { best = &prefixes[k]; break; }
        }
    }
#endif
    if (best) {
        restore_fresh(*best);
        if (CurrentLength == count) return;
    }
#if !defined(PMR_NO_DD_PREFIX)
    // Checkpoint only after an outer append has completely returned.
    // A slice of the final rows would carry the wrong scale history.
    for (int k = 0; k < 4; ++k) {
        const int boundary = 16 << k;
        if (boundary >= count) break;
        if (boundary <= CurrentLength) continue;
        while (CurrentLength < boundary) AddElement(scale * inputs[CurrentLength]);
        remember(prefixes[k], boundary, 1u << 20);
    }
#endif
#endif
    while (CurrentLength < count) AddElement(scale * inputs[CurrentLength]);
#if !defined(PMR_REFERENCE_DD) && !defined(PMR_NO_DD_CACHE) && !defined(__FAST_MATH__)
    remember(saved, count, 16u << 20);
#endif
}

void AddElement(double znew, int force_s = 0, double force_mu = 0){
	int k,n,N; ExExFloat curr; n = CurrentLength; N = maxlen+extralen; z[n] = znew; CurrentLength++;
	if(CurrentLength==1){
		s = (force_s == 0) ? 1 : force_s;
		mu = (force_mu == 0) ? z[0] : force_mu;
		expmu.init_expmu(mu);
		h[0] = 1; for(k=1;k<=N;k++) h[k] = h[k-1]/s;
		if(mu != z[0]) for(k=N;k>0;k--) h[k-1] += h[k]*(z[0]-mu)/k;
		curr = expmu*h[0]; for(k=0;k<s-1;k++) { ddd[k*maxlen] = curr; curr*=h[0];}
		divdiffs[0].init_expmu(z[0]); // alternatively: divdiffs[0] = curr;
	} else if(s_changed()||(CurrentLength>=maxlen)) AddAll(CurrentLength, force_s);
	else{
		for(k=N;k>n;k--) h[k-1] += h[k]*(z[n]-mu)/k; curr = expmu*h[n];
		for(k=n;k>=1;k--) h[k-1] = (h[k-1]*n + h[k]*(z[n]-z[n-k]))/(n-k+1);
		for(k=0;k<s-1;k++){
			ddd[k*maxlen+n] = curr;
			curr = ExExFloat::dot(ddd + k*maxlen, h, n);
		}
		divdiffs[n] = curr;
	}
}

void RemoveElement(){ 
	int k,n,N;
	if(CurrentLength>=1){ 
		n = CurrentLength - 1; N = maxlen+extralen;
		for(k=1;k<=n;k++) h[k-1] = (h[k-1]*(n-k+1) - h[k]*(z[n]-z[n-k]))/n;
		for(k=n+1;k<=N;k++) h[k-1] -= h[k]*(z[n]-mu)/k;
		CurrentLength--;
	}
}

int RemoveValue(double value, int force_s = 0, double force_mu = 0){ // remove from bulk
	int j,k,n = CurrentLength - 1,found = 0;
	for(k=n;k>=0;k--) if(z[k] == value){
		for(j=n;j>=k;j--) RemoveElement();
		for(j=k;j<n;j++) AddElement(z[j+1],force_s,force_mu);
		found = 1; break;
	}
	return found;
}

void AddAll(int len, int force_s = 0){ // input is taken from z, output is written to divdiffs, size of z should be not smaller than len
	int i,s; CurrentLength = 0;
	if(force_s == 0) s = (int)ceil(maxAbsDiff(z,len)/3.5); else s = force_s;
	if((s > smax)||(len >= maxlen)){
		i = maxlen; Backupz(i); FreeMem();
		if(s > smax) smax = max(smax*2,s);
		if(len >= maxlen) maxlen = max(maxlen*2,len);
		AllocateMem(); Restorez(i);
	}
	AddElement(z[0],s,mean(z,len));
	for(i=1;i<len;i++) AddElement(z[i]); // calculates the vector (d[z_0], 1! d[z_0,z_1], ..., n! d[z_0,z_1,...,z_n]).
}
};
