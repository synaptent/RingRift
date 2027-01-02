// Self-contained Square8 rule comparison player. Same search, same value function, same budgets in every arm.
// The value function has NO term for stacks. Rules enter only through the points they award and the target.
#include "rules.h"
#include "clock.h"
#include <iostream>
#include <random>
#include <cmath>
#include <chrono>
static const Rule ARMS[]={{0,18,18,"ord18"},{0,24,24,"ord24"},{1,18,18,"sim18"},{1,24,24,"sim24"},{2,48,24,"mul48"},{2,54,24,"mul54"},{2,36,18,"mul36r18"},{2,24,24,"mul24"},{2,36,24,"mul36"},{2,18,18,"mul18"},{2,30,24,"mul30"},{2,42,24,"mul42"},{3,36,24,"cap36"},{4,36,24,"floor36"},{3,24,24,"cap24"},{4,24,24,"floor24"},{1,30,24,"sim30"},{2,36,18,"mul36s"},{0,24,24,"ord24a",1},{0,24,24,"ord24b",2},{1,24,24,"sim24a",1},{1,24,24,"sim24b",2},{2,24,24,"mul24a",1},{2,24,24,"mul24b",2},{2,36,24,"mul36a",1},{2,36,24,"mul36b",2},{2,48,24,"mul48a",1},{2,48,24,"mul48b",2},{2,54,24,"mul54a",1},{2,54,24,"mul54b",2},{2,36,24,"mul36c",3},{2,48,24,"mul48c",3},{1,24,24,"sim24c",3}};
struct Rng{u64 s;u64 n(){s+=0x9E3779B97F4A7C15ULL;return mix(s);}int i(int k){return (int)((unsigned __int128)n()*k>>64);}double u(){return (n()>>11)*0x1.0p-53;}};
static int ctl(const S&s,int p){int k=0;for(int i=0;i<s.n;i++)k+=top(s.st[i])==p;return k;}
static inline double f1(double x){return x+0.4*x*x;}
// value for p. Points share, territory share, markers, rings still in play. Nothing about stacks.
static double val(const S&s,int p){if(s.win>=0)return s.win==p?100:-100;double v=0;for(int q=0;q<2;q++){double w=f1((double)s.pt[q]/RU.T)+f1(__builtin_popcountll(s.c[q])/(double)TWIN)+(HEX?0.38/NCELL:0.006)*__builtin_popcountll(s.m[q])+0.10*(s.hand[q]+ringsOn(s,q))/RU.rings;v+=q==p?w:-w;}return v;}
struct NoCB{bool operator()(const S&,const Path&){return false;}};
static NoCB nocb;static HS hsD(4);
static std::vector<int> VC;
// one random legal turn
struct Samp:Turn<NoCB>{Rng&r;Samp(int p,Rng&r):Turn<NoCB>(p,nocb,hsD),r(r){}struct Op{u8 d,j,l;};
 int opts(const S&s,int i,Op*mv,int&nm,Op*cp,int&nc){const Stk&k=s.st[i];u64 col=s.c[0]|s.c[1];int h=capOf(k);nm=nc=0;for(int d=0;d<ND;d++){int n=RL[k.cell][d];for(int j=0;j<n;j++){int q=RAY[k.cell][d][j];if(col>>q&1)break;if(s.occ>>q&1){if(!(s.lk>>q&1)&&h>=capOf(s.st[findS(s,q)]))for(int l=j+1;l<n;l++){int z=RAY[k.cell][d][l];if((col|s.occ)>>z&1)break;if(l+1>=k.h)cp[nc++]={(u8)d,(u8)j,(u8)l};}break;}if(j+1>=k.h)mv[nm++]={(u8)d,(u8)j,0};}}return nm+nc;}
 int doMove(S&s,int i,Op o){int c=s.st[i].cell,w=ways(s.st[i],false),lv=w>1?r.i(w):0;if(!lv)s.m[p]|=BIT(c);for(int j=0;j<o.j;j++)passM(s,p,RAY[c][o.d][j]);int q=RAY[c][o.d][o.j],e=s.elim[p],left=lv?leave(s.st[i],lv):0;bool ok=land(s,i,q);if(lv){addStk(s,c,1,left);s.lk|=BIT(c);}s.nc=s.elim[p]>e;return ok?findS(s,q):-1;}
 int doCap(S&u,int a,Op o){int c=u.st[a].cell,q=RAY[c][o.d][o.j],z=RAY[c][o.d][o.l],w=ways(u.st[a],true),lv=w>1?r.i(w):0;if(!lv)u.m[p]|=BIT(c);for(int l=0;l<o.l;l++)if(l!=o.j)passM(u,p,RAY[c][o.d][l]);int b=findS(u,q);Stk&T=u.st[b];int rr=top(T);T.h--;T.bits&=T.h?(BIT(T.h)-1):0;Stk&K=u.st[a];int left=lv?leave(K,lv):0;K.bits=(K.bits<<1)|rr;K.h++;u.occ&=~BIT(c);K.cell=z;if(!T.h){u.occ&=~BIT(q);u.st[b]=u.st[--u.n];if(a==u.n)a=b;}u.occ|=BIT(z);if(lv){addStk(u,c,1,left);u.lk|=BIT(c);a=findS(u,z);}
  if((u.m[0]|u.m[1])>>z&1){u.m[0]&=~BIT(z);u.m[1]&=~BIT(z);elimTop(u,a);}int j=findS(u,z);return j>=0&&top(u.st[j])==p?j:-1;}
 void turn(S&s){c0=ctrl(s,p);e0=s.elim[p];forced=false;int mv[MAXS],n=0;for(int i=0;i<s.n;i++)if(top(s.st[i])==p&&hasMove(s,i))mv[n++]=i;int at=-1;const int NV=VC.size();
  if(s.hand[p]&&(!n||r.u()<0.6)){u64 blk=s.c[0]|s.c[1]|s.m[0]|s.m[1]|~VALID;int off=r.i(NV),tries=n?8:NV;for(int t=0;t<tries&&at<0;t++){int c=VC[n?r.i(NV):(off+t*29)%NV];if(blk>>c&1)continue;if(s.occ>>c&1){int i=findS(s,c);S u=s;Stk&k=u.st[i];k.bits|=(u64)p<<k.h;k.h++;u.hand[p]--;if(hasMove(u,i)){s=u;at=i;}}
    else{double x=r.u();int q=x<.6?1:x<.85?2:3;if(q>s.hand[p])q=s.hand[p];for(;q>=1&&at<0;q--){S u=s;addStk(u,c,q,p?(BIT(q)-1):0);u.hand[p]-=q;if(hasMove(u,u.n-1)){s=u;at=u.n-1;}}}}}
  if(at<0&&n)at=mv[r.i(n)];
  if(at<0){int o[MAXS],k=0;for(int i=0;i<s.n;i++)if(top(s.st[i])==p)o[k++]=i;if(k){elimCap(s,o[r.i(k)]);forced=true;}path.n=0;fin(s);return;}
  Op M[64],C[64];int nm,nc;opts(s,at,M,nm,C,nc);bool chain=false;
  if(nc&&(!nm||r.u()<0.5)){at=doCap(s,at,C[r.i(nc)]);chain=true;}else{at=doMove(s,at,M[r.i(nm)]);if(at>=0){victory(s,p);if(s.win<0){opts(s,at,M,nm,C,nc);if(nc&&r.u()<0.5){at=doCap(s,at,C[r.i(nc)]);chain=true;}}}}
  victory(s,p);while(s.win<0&&chain&&at>=0){opts(s,at,M,nm,C,nc);if(!nc)break;at=doCap(s,at,C[r.i(nc)]);victory(s,p);}
  while(s.win<0){u64 m=s.m[p];int bc=-1,bd=0,bl=0,k=0;for(int e=0;e<NLD;e++){int d=LD[e],o=OPP(d);u64 mm=m;while(mm){int c=__builtin_ctzll(mm);mm&=mm-1;if(WRAP&&isLoop(m,c,d)){if(!lowest(c,d))continue;}else if(RL[c][o]&&(m>>RAY[c][o][0]&1))continue;int len=1;while(len<=RL[c][d]&&(m>>RAY[c][d][len-1]&1))len++;if(len>=LL&&r.i(++k)==0){bc=c;bd=d;bl=len;}}}
   if(bc<0)break;s.rl.line|=1;int a=0,b=bl;bool part=bl>LL&&r.u()<.5;if(part){a=r.i(bl-LL+1);b=a+LL;}for(int j=a;j<b;j++){u64 x=BIT(j?RAY[bc][bd][j-1]:bc);s.m[p]&=~x;s.c[p]|=x;}victory(s,p);
   if(s.win<0&&!part){int o[MAXS],q=0;for(int i=0;i<s.n;i++)if(top(s.st[i])==p)o[q++]=i;if(q){elimTop(s,o[r.i(q)]);victory(s,p);}}}
  while(s.win<0&&s.n&&ctrl(s,p)){u64 A[2]={0,0};bool act[2]={false,false};for(int i=0;i<s.n;i++){A[top(s.st[i])]|=BIT(s.st[i].cell);int pc=__builtin_popcountll(s.st[i].bits);if(pc)act[1]=true;if(pc<s.st[i].h)act[0]=true;}
   int na=act[0]+act[1],k=0;u64 col=s.c[0]|s.c[1],pick=0;for(int bc=0;bc<3;bc++){if(bc<2&&!s.m[bc])continue;u64 rem=VALID&~(col|(bc<2?s.m[bc]:0)),fre=rem;while(rem){u64 g=flood(rem&-rem,fre);rem&=~g;int rep=((g&A[0])!=0)+((g&A[1])!=0);if(rep>=na||!(A[p]&~g)||(RU.ta==3&&__builtin_popcountll(A[p]&~g)<2))continue;if(r.i(++k)==0)pick=g;}}
   if(!pick||r.u()<.15)break;s.rl.line|=2;u64 mk=s.m[0]|s.m[1],bd=nbT(pick)&~pick&mk;for(int i=s.n-1;i>=0;i--)if(pick>>s.st[i].cell&1){s.elim[p]+=s.st[i].h;delS(s,i);}s.m[0]&=~(pick|bd);s.m[1]&=~(pick|bd);s.c[p]|=pick|bd;victory(s,p);if(s.win>=0)break;int o[MAXS],q=0;for(int i=0;i<s.n;i++)if(top(s.st[i])==p)o[q++]=i;if(!q)break;elimCap(s,o[r.i(q)]);victory(s,p);}
  path.n=0;fin(s);}
};
// playout: both sides take the best of 4 random legal turns by val()
static double playout(S s,int me,Rng&r){for(int t=0;t<90;t++){lpsStart(s);if(s.win>=0)break;int p=s.pl;S b;double bv=-1e9;for(int k=0;k<4;k++){S u=s;Samp q(p,r);q.turn(u);double v=val(u,p)+1e-6*r.u();if(v>bv){bv=v;b=u;}if(v>50)break;}s=b;if(s.win>=0)break;}
 if(s.win>=0)return s.win==me;double v=val(s,me);return v>0?0.75:v<0?0.25:0.5;}
struct Cand{S s;Path p;double v,w=0;int n=0;double q()const{return n?w/n:0;}};
static bool CARE=false,LIGHT=false; // level 5 looks further, level 3 less far
enum{NEUTRAL,SNIPER,STRICT,TWOPLY,TWOSNIPER,BUILDER,HUNTER,BIGBUILDER,BIGSNIPER,CAREFUL,CARESNIPER,CAREBUILDER,CAMPER,CARESTRICT,LANDER};static const char*PN[]={"neutral","sniper","strict","twoply","twosniper","builder","hunter","bigbuilder","bigsniper","careful","caresniper","carebuilder","camper","carestrict"};
struct Info{int legal=0,cands=0,near=0,kinds=0;double w=0;};
static HS hsR(16),hsQ(16);
// QL: steps after which the search for a win at once gives up; STRONG: search to the end everywhere, keep the best turns when there are very many, look two turns ahead on the wrap-around board too
static u64 QL=400000;static bool STRONG=false;static int DEFN=60,ATTN=100;
// STRONG: steps spent so far this turn on looking two turns ahead, and where that look ends (15 million for own forced wins, 30 million more for the opponent's)
static u64 WORK=0,WMAX=~0ULL;static long SHORT=0;
// opponent's best reply by val; returns value for me; -100 when the opponent wins at once
static double replyVal(const S&s,int me,bool winOnly){S t=s;lpsStart(t);if(t.win>=0)return t.win==me?100:-100;int o=1-me;double best=-1e9;auto cb=[&](const S&e,const Path&){double v=e.win==o?100:winOnly?-1:val(e,o);if(v>best)best=v;return best>50;};Turn<decltype(cb)> T(o,cb,hsQ,winOnly?QL:400000);T.run(t);return -best;}
static HS hsN(16);
// can player q win at once if it is q to move in s?
static bool canWin(const S&s0,int q,HS&h){S s=s0;s.pl=q;auto cb=[&](const S&e,const Path&){return e.win==q;};Turn<decltype(cb)> T(q,cb,h,QL);bool w=T.run(s);WORK+=T.nodes;return w;}
// s: opponent of a to move, a threatens. True when no reply stops a from winning next turn (win in two).
static bool forced2(const S&s,int a){S t=s;lpsStart(t);if(t.win>=0)return t.win==a;if(WORK>WMAX||rush()||!canWin(t,a,hsN))return false;int o=1-a;auto cb=[&](const S&e,const Path&){if(e.win==o||WORK>WMAX||rush())return true;if(e.win==a)return false;S u=e;lpsStart(u);if(u.win>=0)return u.win==o;return !canWin(u,a,hsN);};Turn<decltype(cb)> T(o,cb,hsQ,STRONG?QL:400000);return !T.run(t);}
struct End{S s;Path p;double v;};
static std::vector<End> EV,EO;
// very many turns: keep the best 25,000 by value and the best 3,000 for every number of own stacks
static void trim(std::vector<End>&V,int p){std::vector<int> x(V.size());for(size_t i=0;i<x.size();i++)x[i]=i;std::sort(x.begin(),x.end(),[&](int a,int b){return V[a].v>V[b].v;});int n=0,k[5]={};std::vector<End> W;W.reserve(80000);for(int i:x){int c=std::min(4,ctl(V[i].s,p));bool a=n<25000,b=k[c]<3000;if(!a&&!b)continue;W.push_back(V[i]);n++;k[c]++;}V.swap(W);}
// WALL (clock.h): seconds on the clock for the whole turn; near its end each part goes on with what it has.
// LIMIT: processor seconds for the looks further ahead (0: no limit). Half of it is for the player's own forced wins; a turn whose check is cut short counts as safe.
static double LIMIT=0;static bool late(double part=1){return rush(part)||(LIMIT>0&&clock()>part*LIMIT*CLOCKS_PER_SEC);}
static int ATT=100;static const int DEF=60;static int SAVED=0,NOESC=0; // careful: turns found only further down the list; turns where every one tried loses
static Cand choose(const S&s,int type,int budget,Rng&r,Info&I){ATT=STRONG?ATTN:CARE?400:100; // strong players also look for their own forced wins among 400 turns, not 100
 int p=s.pl;const int KC=5,KT=12;bool sn=type==SNIPER||type==TWOSNIPER||type==BIGSNIPER||type==CARESNIPER,two=type==TWOPLY||type==TWOSNIPER;double pen=type==BIGSNIPER?0.05:sn||type==CAMPER?0.02:0;
 // camper: wants exactly one stack of its own and no other rings on the board
 auto own=[&](const S&e){int n=ringsOn(e,p);if(type!=CAMPER)return n;int k=ctl(e,p);return k==0?3:2*(k-1)+(n-1);};
 double bon=type==BUILDER||type==CAREBUILDER?0.02:type==BIGBUILDER?0.05:0,hun=type==HUNTER?0.03:0,lan=type==LANDER?0.012:0;EV.clear();auto ld=[&](const S&e){return lan*std::min(24,__builtin_popcountll(e.c[p]));};
 bool won=false,ez=false;auto cb=[&](const S&e,const Path&pa){I.legal++;if(STRONG&&EV.size()>=80000&&e.win!=p)trim(EV,p);if(STRONG||EV.size()<60000||e.win==p)EV.push_back({e,pa,val(e,p)+1e-5*r.u()});if(e.win==p){won=true;return true;}EV.back().v+=ld(e)-pen*own(e);if(bon||hun)EV.back().v+=bon*std::min(4,ctl(e,p))-hun*std::min(4,ctl(e,1-p));if(!ringsOn(e,p))ez=true;return !(I.legal&255)&&rush(.4);};
 Turn<decltype(cb)> T(p,cb,hsR,STRONG?QL:3000000);T.run(s);auto mk=[&](const End&e){Cand c;c.s=e.s;c.p=e.p;c.v=e.v;return c;};
 if(won){Cand W=mk(EV.back());W.w=W.n=1;I.w=1;I.cands=I.near=I.kinds=1;return W;}
 std::vector<int> ix;for(size_t i=0;i<EV.size();i++)if((type!=STRICT&&type!=CARESTRICT)||!ez||!ringsOn(EV[i].s,p))ix.push_back(i);std::sort(ix.begin(),ix.end(),[&](int a,int b){return EV[a].v>EV[b].v;});
 // forced win in two among the best ATT/2 by value and ATT/2 at random
 WORK=0;WMAX=STRONG?15000000:~0ULL;if(!LIGHT){int n=ix.size();for(int k=0;k<std::min(ATT,n)&&!late(.5);k++){int i=k<ATT/2||n<=ATT?ix[k]:ix[r.i(n)];if(forced2(EV[i].s,p)){Cand W=mk(EV[i]);W.w=W.n=1;I.w=1;I.cands=I.near=I.kinds=1;return W;}}}
 // shortlist: safe turns only (no winning reply), best by value overall and best few for every number of own stacks kept
 std::vector<Cand> C;int cls[5]={0},tp=0,tested=0;for(int i:ix){const S&e=EV[i].s;int k=std::min(4,ctl(e,p));bool a=tp<KT,b=cls[k]<KC;if(!a&&!b)continue;if((tested>=500&&C.size()>=8)||rush(.7))break;tested++;if(replyVal(e,p,true)<-50)continue;C.push_back(mk(EV[i]));if(a)tp++;if(b)cls[k]++;}
 if(C.empty())for(int k=0;k<(int)ix.size()&&k<12;k++)C.push_back(mk(EV[ix[k]]));
 I.cands=C.size();auto sc=[&](const Cand&c){return c.q()+ld(c.s)-(two?0:pen*std::min(6,own(c.s)))+(bon||hun?bon*std::min(4,ctl(c.s,p))-hun*std::min(4,ctl(c.s,1-p)):0);};
 if(two){for(auto&c:C){c.w=replyVal(c.s,p,false)-pen*ringsOn(c.s,p)+1e-4*r.u();c.n=1;}std::sort(C.begin(),C.end(),[](const Cand&a,const Cand&b){return a.w>b.w;});}
 else{size_t left=C.size();int per=budget/4;while(1){int each=std::max(4,(int)(per/left));for(size_t i=0;i<left;i++)for(int k=0;k<each&&(!k||!rush(.8));k++){C[i].w+=playout(C[i].s,p,r);C[i].n++;}std::sort(C.begin(),C.begin()+left,[&](const Cand&a,const Cand&b){return sc(a)>sc(b);});if(left<=4||rush(.8))break;left=left<=8?4:(left+1)/2;}}
 // careful players: every shortlisted turn in order, up to WIDE opponent replies each (all of them when there are fewer), then up to MORE further safe turns down the list
 if(CARE){const int WIDE=800,MORE=60;int o=1-p;
  auto lostTo=[&](const S&e){if(late())return false;S t=e;lpsStart(t);if(t.win>=0)return t.win!=p;EO.clear();bool atOnce=false;auto cb2=[&](const S&x,const Path&pa){if(x.win==o){atOnce=true;return true;}EO.push_back({x,pa,val(x,o)});return false;};Turn<decltype(cb2)> Q(o,cb2,hsQ,2000000);Q.run(t);if(atOnce)return true;int n=EO.size(),h=std::min(n,WIDE/2);std::vector<int> jx(n);for(int q=0;q<n;q++)jx[q]=q;std::partial_sort(jx.begin(),jx.begin()+h,jx.end(),[&](int a,int b){return EO[a].v>EO[b].v;});
   if(n>WIDE)for(int q=h;q<WIDE;q++)std::swap(jx[q],jx[q+r.i(n-q)]);for(int q=0;q<std::min(n,WIDE)&&!late();q++)if(EO[jx[q]].s.win<0&&forced2(EO[jx[q]].s,o))return true;return false;};
  size_t pick=0;bool ok=false;for(size_t c=0;c<C.size()&&!ok;c++)if(!lostTo(C[c].s)){pick=c;ok=true;}
  if(!ok){std::vector<std::string> had;for(auto&c:C)had.push_back(dump(c.s));int more=0,seenN=0;for(int i:ix){if(more>=MORE||seenN>=1500||rush())break;seenN++;const S&e=EV[i].s;if(replyVal(e,p,true)<-50)continue;if(std::find(had.begin(),had.end(),dump(e))!=had.end())continue;more++;if(!lostTo(e)){C.push_back(mk(EV[i]));C.back().n=1;C.back().w=C[0].q();pick=C.size()-1;ok=true;SAVED++;break;}}}
  if(!ok)NOESC++;
  I.near=0;double b=C[pick].q();u64 ks=0;for(auto&c:C)if(c.n>=C[pick].n/2&&c.q()>=b-0.05){I.near++;ks|=1<<std::min(5,ctl(c.s,p));}I.kinds=__builtin_popcountll(ks);I.w=b;return C[pick];}
 // drop a leading turn if the opponent is found to have a forced win in two against it
 if(WORK>WMAX)SHORT++;WORK=0;WMAX=STRONG?30000000:~0ULL;size_t pick=0;if(!LIGHT)for(size_t c=0;c<std::min<size_t>(C.size(),two?4:3);c++){if(rush()){pick=c;break;}S t=C[c].s;lpsStart(t);if(t.win>=0){if(t.win==p){pick=c;break;}continue;}int o=1-p;EO.clear();auto cb2=[&](const S&e,const Path&pa){if(STRONG&&EO.size()>=80000)trim(EO,o);if(STRONG||EO.size()<60000)EO.push_back({e,pa,val(e,o)});return false;};Turn<decltype(cb2)> Q(o,cb2,hsQ,STRONG?3000000:400000);Q.run(t);int n=EO.size();std::vector<int> jx(n);for(int i=0;i<n;i++)jx[i]=i;int D=STRONG?DEFN:DEF,h=std::min(n,D/2);std::partial_sort(jx.begin(),jx.begin()+h,jx.end(),[&](int a,int b){return EO[a].v>EO[b].v;});bool lost=false;for(int k=0;k<std::min(n,D)&&!lost;k++){int i=k<h?jx[k]:jx[r.i(n)];if(EO[i].s.win<0&&forced2(EO[i].s,o))lost=true;}if(!lost){pick=c;break;}I.near=-1;}
 I.near=0;double b=C[pick].q();u64 ks=0;if(!two)for(auto&c:C)if(c.n>=C[pick].n/2&&c.q()>=b-0.05){I.near++;ks|=1<<std::min(5,ctl(c.s,p));}I.kinds=__builtin_popcountll(ks);I.w=two?0:b;return C[pick];}

// Levels 1 and 2 only compare the positions after their own turn, with an error of judgement. Level 2 also avoids turns that lose at once.
static Cand simple(const S&s,int type,int level,Rng&r){int p=s.pl;std::vector<End> A;double err=level==1?0.15:0.05;bool won=false;
 auto style=[&](const S&e){int n=ctl(e,p),k=ringsOn(e,p);return type==SNIPER?-0.02*k:type==CAMPER?-0.02*(n==0?3:2*(n-1)+(k-1)):type==BUILDER?0.02*std::min(4,n):type==HUNTER?-0.03*std::min(4,ctl(e,1-p)):type==LANDER?0.012*std::min(24,__builtin_popcountll(e.c[p])):0;};
 auto cb=[&](const S&e,const Path&pa){if(e.win==p)won=true;if(won||A.size()<60000)A.push_back({e,pa,val(e,p)+style(e)+err*r.u()});return won;};
 Turn<decltype(cb)> T(p,cb,hsR,3000000);T.run(s);auto mk=[&](const End&e){Cand c;c.s=e.s;c.p=e.p;c.v=e.v;return c;};if(won)return mk(A.back());
 std::sort(A.begin(),A.end(),[](const End&a,const End&b){return a.v>b.v;});if(level==2)for(size_t i=0;i<A.size()&&i<300;i++)if(replyVal(A[i].s,p,true)>=-50)return mk(A[i]);return mk(A[0]);}
static const int BUD[6]={0,0,0,400,4000,16000};
static Cand turnOf(const S&s,int type,int level,Rng&r){if(level<3)return simple(s,type,level,r);CARE=level==5&&!WRAP&&!STRONG;LIGHT=level==3||(WRAP&&!STRONG); // looking two turns ahead takes far too long on the wrap-around board
 Info I;return choose(s,type,BUD[level],r,I);}
static bool okStyle(int t){return t==NEUTRAL||t==SNIPER||t==BUILDER||t==HUNTER||t==CAMPER||t==LANDER;}
// One turn for the page. Input: "STYLE LEVEL SEED [wrap TARGET RINGS [4|8]]", then one line per turn so far, "BOARD | P1POINTS,P2POINTS";
// the last line is the position to play. Output: "BOARD | POINTS | STEPS", or "OVER" when last player standing has ended the game.
// STYLE LEVEL SEED reg TARGET RINGS [1] is the regular board with another target, 1 = a claim needs another stack that stays.
// With arguments: [WRAP=TARGET,RINGS[,4|8]] bots match STYLE LEVEL STYLE LEVEL PAIRS SEED plays pairs of games from random openings, seats swapped.
int main(int ac,char**av){initTables();for(auto&a:ARMS)if(!strcmp(a.name,"mul36"))RU=a;
 if(const char*w=getenv("WRAP")){int tg,rg,jn=8,kp=0;if(sscanf(w,"%d,%d,%d,%d",&tg,&rg,&jn,&kp)>=2){WRAP=true;KING=jn!=4;initTables();RU={2,tg,rg,"wrap"};if(kp)RU.ta=3;}}
 if(ac==8&&!strcmp(av[1],"match")){int ty[2]={atoi(av[2]),atoi(av[4])},lv[2]={atoi(av[3]),atoi(av[5])},n=atoi(av[6]);u64 sd=atoll(av[7]);double w=0;int by[6]={},len=0,land[2]={},st[2]={},tn[2]={};double sec[2]={};
  for(int g=0;g<n;g++)for(int sw=0;sw<2;sw++){S s;Rng o{mix(sd+g*7919+77)};for(int t=0;t<=2;){if(t==2){if(replyVal(s,1-s.pl,true)<-50){s=S();t=0;continue;}break;}S u=s;int sv=u.hand[u.pl];Samp q(u.pl,o);q.turn(u);if(u.win>=0||u.elim[0]+u.elim[1]||(u.c[0]|u.c[1])||sv-u.hand[s.pl]!=1||u.n!=t+1)continue;s=u;t++;}
   Rng r{mix(sd*1000003+g*31+sw)};int t=0;for(;t<200;t++){lpsStart(s);if(s.win>=0)break;int who=s.pl^sw;clock_t c0=clock();Cand c=turnOf(s,ty[who],lv[who],r);sec[who]+=double(clock()-c0)/CLOCKS_PER_SEC;s=c.s;st[who]+=ctl(s,s.pl^1);tn[who]++;if(s.win>=0)break;}
   if(s.win<0){w+=.5;by[0]++;}else{w+=(s.win^sw)==0;by[(int)s.how]++;}len+=t+1;for(int q=0;q<2;q++)land[q^sw]+=__builtin_popcountll(s.c[q]);}
  printf("style %d level %d v style %d level %d: %.1f of %d | points %d territory %d last-player %d stalemate %d open %d | turns %.1f | land %.1f v %.1f | stacks %.2f v %.2f | sec a turn %.3f v %.3f\n",ty[0],lv[0],ty[1],lv[1],w,2*n,by[1],by[2],by[3]+by[5],by[4],by[0],len/(2.0*n),land[0]/(2.0*n),land[1]/(2.0*n),st[0]/(double)tn[0],st[1]/(double)tn[1],sec[0]/tn[0],sec[1]/tn[1]);return 0;}
 std::string l;std::getline(std::cin,l);int ty=-1,lv=-1,tg,rg,jn=8,kp=0;unsigned long long seed=0;if(sscanf(l.c_str(),"%*d %*d %*u wrap %d %d %d %d",&tg,&rg,&jn,&kp)>=2){WRAP=true;KING=jn!=4;initTables();RU={2,tg,rg,"wrap"};if(kp)RU.ta=3;} // RU.ta 3: a claim paid with a cap needs another stack of yours that stays
 if(sscanf(l.c_str(),"%*d %*d %*u reg %d %d %d",&tg,&rg,&kp)>=2){RU={2,tg,rg,"reg"};if(kp)RU.ta=3;}
 if(sscanf(l.c_str(),"%d %d %llu",&ty,&lv,&seed)!=3||!okStyle(ty)||lv<1||lv>5)return 2;
 S s;bool any=false;while(std::getline(std::cin,l)){size_t k=l.find(" | ");if(k==std::string::npos)continue;S n=parse(l.substr(0,k));int a,b;if(sscanf(l.c_str()+k+3,"%d,%d",&a,&b)!=2)return 3;n.pt[0]=a;n.pt[1]=b;if(any)memcpy(n.ct,s.ct,sizeof(n.ct));readReal(n,l.c_str()+k);s=n;any=true;lpsStart(s);if(s.win>=0){puts("OVER");return 0;}}
 if(!any)return 4;Rng r{mix(seed)};QL=~0ULL;if(lv==5&&WRAP){STRONG=true;ATTN=60;DEFN=40;} // no win at once is missed; level 5 looks two turns ahead on the wrap-around board too
 Cand c=turnOf(s,ty,lv,r);printf("%s | %d,%d | %s\n",dump(c.s).c_str(),c.s.pt[0],c.s.pt[1],pstr(c.p).c_str());}
