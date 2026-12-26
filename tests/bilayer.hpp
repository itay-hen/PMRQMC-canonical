// Triangular bilayer input for PMRQMC-canonical. No sampling routines.
// Each dimer uses bit i (low) and i+M (high), 00 = s and 01,10,11 = triplets.
#include <cassert>
#include <array>
const int M=SIDE*SIDE,N=2*M,B=3*M,Nop=3*B,Ncycles=7*M+4;
std::bitset<N> P_matrix[Nop];
std::bitset<Nop> cycles[Ncycles];
const int D0_size=3*M+3*B,D_maxsize=8;
double D0_coeff[D0_size],D_coeff[Nop][D_maxsize];
int D_size[Nop];
std::bitset<N> D0_product[D0_size], D_product[Nop][D_maxsize];
int loc(int a,int b){return (a%SIDE)*SIDE+b%SIDE;}
struct InputModel {
 InputModel(){
  std::ifstream file("Jd.txt"); double d;file>>d;assert(file && d<0);
  int nd=0,nc=0;
  auto diag=[&](double c,std::initializer_list<int> bits){
     D0_coeff[nd]=c;for(int k:bits)D0_product[nd].set(k);++nd;
  };
  auto tri=[&](int i,int j,int k){cycles[nc].set(i).set(j).set(k);nc++;};
  auto bond=[&](int e,int i,int j){
     diag(-.125,{i,j});diag(-.125,{i+M,j+M});diag(-.125,{i,i+M,j,j+M});
     tri(e,e+B,e+2*B);
     for(int f=1;f<4;f++){
       int k=(f-1)*B+e,idx[]={i,i+M,j,j+M};
       for(int r=0;r<4;r++)if((5*f)>>r&1)P_matrix[k].set(idx[r]);
       // Exact Walsh transform of the local matrix elements, in twentieths.
       // The Z convention in mainQMC.hpp is +1 for a set bit.
       for(int mask=0;mask<16;mask++){
          int coeff=0;
          for(int a=0;a<4;a++)for(int b=0;b<4;b++){
             int val=a==b ? ((!a||a==f)?-17:-7) : ((a^b)==f ? ((!a||!b)?-27:-3):0);
             coeff+=std::bitset<4>(mask&~(a+4*b)).count()%2?-val:val;
          }
          if(!coeff)continue;
          int r=D_size[k]++;assert(r<D_maxsize);
          D_coeff[k][r]=coeff/320.;
          for(int h=0;h<4;h++)if(mask>>h&1)D_product[k][r].set(idx[h]);
       }
     }
  };
  for(int a=0;a<SIDE;a++)for(int b=0;b<SIDE;b++){
     int i=loc(a,b),u=loc(a+1,b),v=loc(a,b+1);
     diag(d/4,{i});diag(d/4,{i+M});diag(-d/4,{i,i+M});
     bond(3*i,i,u);bond(3*i+1,i,v);bond(3*i+2,i,loc(a+1,b+1));
     for(int f:{0,B}){
         tri(f+3*i,f+3*u+1,f+3*i+2);
         tri(f+3*i+1,f+3*v,f+3*i+2);
     }
  }
  for(int f:{0,B}){
     for(int i=0;i<SIDE;i++)cycles[nc].set(f+3*loc(i,0));++nc;
     for(int i=0;i<SIDE;i++)cycles[nc].set(f+3*loc(0,i)+1);++nc;
  }
  assert(nd==D0_size && nc==Ncycles);
 }
} make_input;
