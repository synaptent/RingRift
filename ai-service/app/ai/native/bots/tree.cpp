// tier: one player for every board and rule set; its strength is set only by the number of trial games per turn.
// tier JOBS OUT SECONDS : job line "BOARD KIND RINGS TARGET TA LEVEL_A LEVEL_B FIRST LAST"; seed k = one random opening played twice, seats swapped.
//  BOARD s8 h4 w8 x8; KIND 0 today's scoring, 2 rings x stacks; TA 3 = a claim must leave a stack, else 0.
//  LEVEL xN,UC,LEN,EXP,STACK,SCALE,K : the tree search with settings: curiosity, trial games end after LEN turns and are judged by the value, a position is opened after EXP visits, worth of a stack, steepness of the judgement, K random turns to choose from
//  LEVEL wN,UC,LEN,EXP,K : the tree search with the judgement fitted to this rule set (weights/BOARD_KIND_RINGS_TARGET_TA.txt); hNN = gNN with that judgement
//  LEVEL vN,... and iNN: the same as w and h with the second fit (weights2/, from games of the w players)
//  LEVEL r random | gNN best position after its own turn in NN% of turns, else random | mN tree search with N trial games a turn
// tier turn BOARD KIND RINGS TARGET TA LEVEL SEED [CLOCK] : positions "BOARD | P1POINTS,P2POINTS" on stdin, answers for the last one.
//  CLOCK: seconds on the clock for the whole turn, however busy the computer is; the best turn found by then is played.
#include "rules.h"
#include "clock.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <cmath>
#include <memory>
#include <map>
#include <unistd.h>
struct Rng{u64 s;u64 n(){s+=0x9E3779B97F4A7C15ULL;return mix(s);}int i(int k){return (int)((unsigned __int128)n()*k>>64);}double u(){return (n()>>11)*0x1.0p-53;}};
static std::vector<int> VC;static std::string BD;
static int ctl(const S&s,int p){int k=0;for(int i=0;i<s.n;i++)k+=top(s.st[i])==p;return k;}
struct Par{const double*w=nullptr;double uc=.5;int len=90,exp=8;double st=0,sc=0;int k=4;};static Par P;
static inline double f1(double x){return x+0.4*x*x;}
// simple value: share of the points and of the land needed, markers, rings in play. Same on every board.
// what one player has: points and land as a share of the goal (also squared), markers, rings in hand, on the board, none left to place, stacks 1 / 2 / 3 / 4 or more, height of the caps, tallest own stack, own rings under the other's cap, near the goal
static const int NF=16;
static void feat(const S&s,int q,double*f){double a=(double)s.pt[q]/RU.T,l=__builtin_popcountll(s.c[q])/(double)TWIN;if(a>1)a=1;int k=0,cap=0,tall=0,bur=0;for(int i=0;i<s.n;i++){const Stk&t=s.st[i];int pc=__builtin_popcountll(t.bits),own=q?pc:t.h-pc;if(top(t)==q){k++;cap+=capOf(t);tall=std::max(tall,(int)t.h);}else bur+=own;}
 double R=RU.rings;f[0]=a;f[1]=a*a;f[2]=l;f[3]=l*l;f[4]=__builtin_popcountll(s.m[q])/(double)TWIN;f[5]=s.hand[q]/R;f[6]=ringsOn(s,q)/R;f[7]=s.hand[q]==0;f[8]=k>=1;f[9]=k>=2;f[10]=k>=3;f[11]=std::max(0,k-3)/4.;f[12]=cap/10.;f[13]=tall/10.;f[14]=bur/10.;f[15]=(k==0&&s.hand[q]==0);}
static double val(const S&s,int p){if(s.win>=0)return s.win==p?100:-100;if(P.w){double f[NF],g[NF];feat(s,p,f);feat(s,1-p,g);double v=P.w[NF];for(int i=0;i<NF;i++)v+=P.w[i]*(f[i]-g[i]);return v;}double v=0;for(int q=0;q<2;q++){double w=f1((double)s.pt[q]/RU.T)+f1(__builtin_popcountll(s.c[q])/(double)TWIN)+0.38/NCELL*__builtin_popcountll(s.m[q])+0.10*(s.hand[q]+ringsOn(s,q))/RU.rings;if(P.st)w+=P.st*std::sqrt((double)ctl(s,q));v+=q==p?w:-w;}return v;}
struct NoCB{bool operator()(const S&,const Path&){return false;}};static NoCB nocb;static HS hsD(4);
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
// trial game: both sides take the best of 4 random legal turns
static double trial(S s,int me,Rng&r){for(int t=0;t<P.len;t++){lpsStart(s);if(s.win>=0)break;int p=s.pl;S b;double bv=-1e9;for(int k=0;k<P.k;k++){S u=s;Samp q(p,r);q.turn(u);double v=val(u,p)+1e-6*r.u();if(v>bv){bv=v;b=u;}if(v>50)break;}s=b;if(s.win>=0)break;}
 if(s.win>=0)return s.win==me;double v=val(s,me);if(P.sc)return 1/(1+std::exp(-P.sc*v));return v>0?0.75:v<0?0.25:0.5;}
struct End{S s;Path p;double v;int k;};
static HS hsR(16);static long CUT=0;
// all complete turns of s, the promising ones kept: best by value, best for every number of own stacks, some at random. true = the last one kept wins at once
struct Top{std::vector<End> V;long n=0;size_t K,KC;Top(size_t K,size_t KC):K(K),KC(KC){}
 void trim(){std::vector<int> x(V.size());for(size_t i=0;i<x.size();i++)x[i]=i;std::sort(x.begin(),x.end(),[&](int a,int b){return V[a].v>V[b].v;});std::vector<End> W;size_t t=0,c[5]={};std::unordered_set<u64> h;for(int i:x){End&e=V[i];bool a=t<K,b=c[e.k]<KC;if(!a&&!b)continue;if(!h.insert(hashS(e.s,3)).second)continue;W.push_back(e);t++;c[e.k]++;}V.swap(W);}};
static bool gen(const S&s,Top&T,Rng&r,u64 lim){int p=s.pl;bool won=false;double low=-1e18;auto cb=[&](const S&e,const Path&pa){T.n++;double v=val(e,p);if(e.win==p){T.V.push_back({e,pa,v,4});won=true;return true;}if(e.win>=0)v=-50;v+=1e-5*r.u();T.V.push_back({e,pa,v,std::min(4,ctl(e,p))});if(T.V.size()>=T.K*4+600)T.trim();return !(T.n&255)&&rush(.5);};
 Turn<decltype(cb)> t(p,cb,hsR,lim);t.run(s);CUT+=t.trunc;if(!won)T.trim();return won;}
// order in which turns are tried: mostly by value, every third from the next number of own stacks in turn
static void order(Top&T){size_t n=T.V.size();std::vector<int> o;std::vector<char> u(n,0);size_t a=0,at[5]={};int c=0;while(o.size()<n){while(a<n&&u[a])a++;if(o.size()%3==2){bool ok=false;for(int k=0;k<5&&!ok;k++,c=(c+1)%5){size_t&q=at[c];while(q<n&&(u[q]||T.V[q].k!=c))q++;if(q<n){u[q]=1;o.push_back(q);ok=true;}}if(ok)continue;}if(a<n){u[a]=1;o.push_back(a);}}
 std::vector<End> W;W.reserve(n);for(int i:o)W.push_back(T.V[i]);T.V.swap(W);}
// tree of complete turns. w: wins for the player who moved INTO the node; st: 1 = that player has won for sure, -1 = has lost
struct Node{S s;double w=0;int n=0,st=0;bool open=false;std::vector<End> mv;std::vector<std::unique_ptr<Node>> ch;};
static const u64 LIMR=4000000,LIMN=1000000;
static void expand(Node&N,Rng&r,bool root){N.open=true;Top T(root?260:70,root?40:12);if(gen(N.s,T,r,root?LIMR:LIMN)){N.st=-1;N.mv.push_back(T.V.back());return;}order(T);N.mv.swap(T.V);N.mv.shrink_to_fit();}
static double go(Node&N,Rng&r,int depth){int me=1-N.s.pl; // value for the player who moved into N
 if(N.st){N.n++;double v=N.st>0;N.w+=v;return v;}
 if(!N.open&&(N.n>=P.exp||depth<=1)){expand(N,r,depth==0);if(N.st){N.n++;return 0;}}
 double v;if(!N.open||N.mv.empty())v=trial(N.s,me,r);
 else{size_t can=std::min(N.mv.size(),(size_t)(3+1.6*std::sqrt((double)N.n)));Node*b=nullptr;double bv=-1e9,ln=std::log(N.n+1.0);bool live=false;
  for(auto&c:N.ch){if(c->st<0)continue;live=true;double q=c->w/c->n+P.uc*std::sqrt(ln/c->n);if(q>bv){bv=q;b=c.get();}}
  if(N.ch.size()<can||(!live&&N.ch.size()<N.mv.size())){N.ch.emplace_back(new Node);b=N.ch.back().get();b->s=N.mv[N.ch.size()-1].s;b->s.pl=1-N.s.pl;lpsStart(b->s);if(b->s.win>=0)b->st=b->s.win==N.s.pl?1:-1;}
  else if(!live){N.st=1;N.n++;N.w+=1;return 1;} // every turn looked at loses
  double x=go(*b,r,depth+1);if(b->st>0){N.st=-1;v=0;}else v=1-x;}
 N.n++;N.w+=v;return v;}
struct Ans{S s;Path p;double w;};
static Ans think(const S&s,int sims,Rng&r){Node R;R.s=s;expand(R,r,true);if(R.st)return{R.mv[0].s,R.mv[0].p,1};if(R.mv.size()==1)return{R.mv[0].s,R.mv[0].p,.5};
 for(int k=0;k<sims&&!R.st&&(k%16||!k||!rush());k++)go(R,r,0);
 int b=-1;for(int i=0;i<(int)R.ch.size();i++){auto&c=*R.ch[i];if(c.st>0){b=i;break;}if(c.st<0)continue;if(b<0||c.n>R.ch[b]->n||(c.n==R.ch[b]->n&&c.w>R.ch[b]->w))b=i;}
 if(b<0){b=0;for(int i=1;i<(int)R.ch.size();i++)if(R.ch[i]->n>R.ch[b]->n)b=i;} // all lose: the one that held out longest
 auto&c=*R.ch[b];return{R.mv[b].s,R.mv[b].p,c.st>0?1:c.st<0?0:c.w/std::max(1,c.n)};}
static const double*weights(int gen=1){static std::map<std::string,std::vector<double>> M;static std::string bd;static std::string last;char b[96];snprintf(b,96,gen==2?"weights2/%s_%d_%d_%d_%d.txt":"weights/%s_%d_%d_%d_%d.txt",BD.c_str(),RU.kind,RU.rings,RU.T,RU.ta);auto&v=M[b];if(v.empty()){std::ifstream f(b);if(!f)f.open(BD=="h4"?"weights/h4_2_24_60_3.txt":"weights/s8_2_24_48_3.txt"); /* no fit for this target: the board's own, which counts shares of it */double x;while(f>>x)v.push_back(x);if(v.size()!=NF+1){fprintf(stderr,"no weights %s\n",b);exit(5);}}return v.data();}
static Ans play(const S&s,const std::string&L,Rng&r){P=Par();if(L[0]=='w'||L[0]=='v'){int n;if(sscanf(L.c_str()+1,"%d,%lf,%d,%d,%d",&n,&P.uc,&P.len,&P.exp,&P.k)<1)exit(4);P.sc=1;P.w=weights(L[0]=='v'?2:1);return think(s,n,r);}
 if(L[0]=='h'||L[0]=='i')P.w=weights(L[0]=='i'?2:1);
 if(L[0]=='x'){int n;if(sscanf(L.c_str(),"x%d,%lf,%d,%d,%lf,%lf,%d",&n,&P.uc,&P.len,&P.exp,&P.st,&P.sc,&P.k)<1)exit(4);return think(s,n,r);}
 if(L[0]=='m')return think(s,atoi(L.c_str()+1),r);
 if(L[0]=='r'||r.u()*100>=atoi(L.c_str()+1)){S u=s;Samp q(s.pl,r);q.turn(u);Ans a;a.s=u;a.p.n=0;a.w=.5;return a;}
 Top T(1,0);bool w=gen(s,T,r,LIMR);End&e=w?T.V.back():T.V[0];return{e.s,e.p,.5};}
static bool winsNow(const S&s,int o){S t=s;t.pl=o;auto cb=[&](const S&e,const Path&){return e.win==o;};Turn<decltype(cb)> T(o,cb,hsR,LIMR);return T.run(t);}
static void board(const char*b){BD=b;setBoard(b,4);VC.clear();for(int c=0;c<64;c++)if(VALID>>c&1)VC.push_back(c);}
int main(int ac,char**av){bool LINES=getenv("LINES");
 if((ac==9||ac==10)&&!strcmp(av[1],"turn")){if(ac==10)WALL=atof(av[9]);board(av[2]);RU=Rule{atoi(av[3]),atoi(av[5]),atoi(av[4]),"x",atoi(av[6])};std::string l;S s;bool any=false;while(std::getline(std::cin,l)){size_t k=l.find(" | ");if(k==std::string::npos)continue;S n=parse(l.substr(0,k));int a,b;if(sscanf(l.c_str()+k+3,"%d,%d",&a,&b)!=2)return 3;n.pt[0]=a;n.pt[1]=b;if(any)memcpy(n.ct,s.ct,sizeof(n.ct));readReal(n,l.c_str()+k);s=n;any=true;lpsStart(s);if(s.win>=0){puts("OVER");return 0;}}
  Rng r{mix(atoll(av[8]))};Ans a=play(s,av[7],r);printf("%s | %d,%d | %s\n",dump(a.s).c_str(),a.s.pt[0],a.s.pt[1],pstr(a.p).c_str());return 0;}
 if(ac==7&&!strcmp(av[1],"feat")){board(av[2]);RU=Rule{atoi(av[3]),atoi(av[5]),atoi(av[4]),"x",atoi(av[6])};std::string l;int g=0;while(std::getline(std::cin,l)){size_t k=l.find(";;");if(k==std::string::npos)continue;g++;std::vector<std::string> t;std::string x=l.substr(k+3);size_t a=0,b;while((b=x.find(" / ",a))!=std::string::npos){t.push_back(x.substr(a,b-a));a=b+3;}t.push_back(x.substr(a));
   if(t.back()[0]!='W')continue;int w=t.back()[1]-'1';for(size_t i=1;i+1<t.size();i++){size_t c=t[i].find(" | ");S s=parse(t[i].substr(0,c));int p1,p2;sscanf(t[i].c_str()+c+3,"%d,%d",&p1,&p2);s.pt[0]=p1;s.pt[1]=p2;int p=1-s.pl;double f[NF],h[NF];feat(s,p,f);feat(s,1-p,h);printf("%d %d",g,w==p);for(int j=0;j<NF;j++)printf(" %.4f",f[j]-h[j]);puts("");}}return 0;}
 if(ac<4)return 2;std::vector<std::string> J;{std::ifstream f(av[1]);std::string l;while(std::getline(f,l))if(!l.empty()&&l[0]!='#')J.push_back(l);}std::unordered_set<std::string> have;{std::ifstream f(av[2]);std::string l;while(std::getline(f,l))have.insert(l.substr(0,l.find(" |")));}
 FILE*o=fopen(av[2],"a");setvbuf(o,0,_IOLBF,1<<16);double lim=atof(av[3]);auto t0=std::chrono::steady_clock::now();auto el=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();};
 for(auto&j:J){char b[8],A[48],B[48];int kd,R,T,ta,s0,s1;if(sscanf(j.c_str(),"%7s %d %d %d %d %47s %47s %d %d",b,&kd,&R,&T,&ta,A,B,&s0,&s1)!=9){fprintf(stderr,"bad job %s\n",j.c_str());return 3;}board(b);RU=Rule{kd,T,R,"x",ta};std::string L[2]={A,B};
  for(int sd=s0;sd<=s1;sd++)for(int sw=0;sw<2;sw++){char id[200];snprintf(id,200,"%s k%d R%d T%d a%d %s %s #%d.%d",b,kd,R,T,ta,A,B,sd,sw);if(have.count(id))continue;if(el()>lim||access("STOP",F_OK)==0)return 0;
   S s;Rng g{mix(sd*7919+77)};for(int t=0;t<=2;){if(t==2){if(winsNow(s,s.pl)){s=S();t=0;continue;}break;}S u=s;int sv=u.hand[u.pl];Samp q(u.pl,g);lpsStart(u);q.turn(u);if(u.win>=0||u.elim[0]+u.elim[1]||(u.c[0]|u.c[1])||sv-u.hand[s.pl]!=1||u.n!=t+1)continue;s=u;t++;}
   Rng r{mix((u64)sd*1000003+sw*31+7)};double sec[2]={};int tn[2]={},t=0,idle=0,lastev=0,lead[2]={};std::string ln=dump(s)+" | 0,0";CUT=0;for(;t<250;t++){lpsStart(s);if(s.win>=0)break;int w=s.pl^sw;clock_t c0=clock();Ans a=play(s,L[w],r);sec[w]+=double(clock()-c0)/CLOCKS_PER_SEC;tn[w]++;{int v0=s.pt[0]+s.pt[1]+__builtin_popcountll(s.c[0]|s.c[1]);s=a.s;int v1=s.pt[0]+s.pt[1]+__builtin_popcountll(s.c[0]|s.c[1]);if(v1==v0)idle++;else lastev=t+1;for(int q=0;q<2;q++){auto g=[&](int x){return std::max(s.pt[x]/(double)RU.T,__builtin_popcountll(s.c[x])/(double)TWIN);};if(g(q)>=g(1-q))lead[1-q]=t+1;}}if(LINES)ln+=" / "+dump(s)+" | "+std::to_string(s.pt[0])+","+std::to_string(s.pt[1]);if(s.win>=0){t++;break;}}
   static const char*H[]={"open","points","territory","last","dead","last"};double sc=s.win<0?.5:(s.win^sw)==0;fprintf(o,"%s | A %.1f how %s turns %d pts %d,%d terr %d,%d sec %.4f,%.4f cut %ld idle %d tail %d ahead %d%s%s\n",id,sc,s.win<0?"open":H[s.how],t,s.pt[sw],s.pt[1-sw],__builtin_popcountll(s.c[sw]),__builtin_popcountll(s.c[1-sw]),sec[0]/std::max(1,tn[0]),sec[1]/std::max(1,tn[1]),CUT,idle,t-lastev,s.win<0?0:t-lead[(int)s.win],LINES?" ;; ":"",LINES?ln.c_str():"");}}
}
