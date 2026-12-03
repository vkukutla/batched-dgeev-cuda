// Counts the serial steps and the parallel rounds (windows of W indices, kernel logic of cuda/dgeev_eigvals_batched.cu, which uses W = 32)
// of the DGEBAL scaling phase, for W = 8, 16, 32, 64. The sequence of scalings, and so the result, is the same for every W.
// Build: copy include/lapack_cpp to DIR, add to dgebal.hpp the calls g_sweep_begin(k,l) before the scaling loop and g_scale_event(i) after
// "noconv = true" at the applied scaling; g++ -O2 -std=c++17 -IDIR -Ibench -Itests/common -Itests count_balancing_rounds.cpp
#include <cstdio>
#include <vector>
#include <algorithm>
#include "bench_common.hpp"
#include "lapack_cpp/dgebal.hpp"
static std::vector<std::vector<int>> sweeps; static std::vector<std::pair<int,int>> kl;
void g_sweep_begin(int k,int l){ sweeps.emplace_back(); kl.emplace_back(k,l);}
void g_scale_event(int i){ sweeps.back().push_back(i);}
int main(int argc,char**argv){
  int n = argc>1? atoi(argv[1]):80; int B = argc>2? atoi(argv[2]):200;
  std::vector<double> a((size_t)n*n), sc(n);
  const int Ws[4]={8,16,32,64}; double trw[4]={0,0,0,0};
  double tv=0,tr=0,ts=0; double mn=1e9,mx=0;
  for(int m=0;m<B;++m){
    bench::generate_dpr1_log4_jitter(n,1,m,a.data());
    sweeps.clear(); kl.clear();
    int ilo,ihi,info=0; lapack_cpp::dgebal('B',n,a.data(),n,ilo,ihi,sc.data(),info);
    long visits=0, rounds=0; long nsc=0;
    for(size_t s=0;s<sweeps.size();++s){
      int k=kl[s].first,l=kl[s].second; visits+=l-k+1; nsc+=sweeps[s].size();
      int i0=k;
      while(i0<=l){ int iend=std::min(l,i0+31); ++rounds;
        int first=-1; for(int e: sweeps[s]) if(e>=i0&&e<=iend){first=e;break;}
        if(first<0) i0=iend+1; else i0=first+1; }
    }
    for(int w=0;w<4;++w){ long rw=0;
      for(size_t s=0;s<sweeps.size();++s){ int k=kl[s].first,l=kl[s].second; int i0=k;
        while(i0<=l){ int iend=std::min(l,i0+Ws[w]-1); ++rw;
          int first=-1; for(int e: sweeps[s]) if(e>=i0&&e<=iend){first=e;break;}
          if(first<0) i0=iend+1; else i0=first+1; } }
      trw[w]+=rw; }
    tv+=visits; tr+=rounds; ts+=nsc; mn=std::min<double>(mn,rounds); mx=std::max<double>(mx,rounds);
  }
  printf("n=%d matrices=%d: mean serial visits %.1f, mean parallel rounds %.1f (min %.0f max %.0f), mean scalings %.1f\n",n,B,tv/B,tr/B,mn,mx,ts/B);
  printf("  mean parallel rounds by window size: W=8 %.1f, W=16 %.1f, W=32 %.1f, W=64 %.1f\n",trw[0]/B,trw[1]/B,trw[2]/B,trw[3]/B);
}
