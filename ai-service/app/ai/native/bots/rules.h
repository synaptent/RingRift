// made by make_uni.py from rrn.h and rr_k.h
// Exact 2p square8 RingRift turn engine with recovery, scoring variants and last-player-standing (rr4.h brought to the rules on origin/main of 26 Dec 2026: only markers touching a claimed region collapse, last-player rounds counted from either seat, no instant win over a player with no rings, choice of recovery line). Player 0=A(seat1),1=B(seat2)
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
typedef uint64_t u64; typedef uint8_t u8;
#define BIT(i) (1ULL<<(i))
// Board: squares keep the 8-wide numbering (cell = y*8+x) with VALID masking the cells in use; hexagons are numbered row by row.
static bool HEX=false,WRAP=false,KING=false,HWRAP=false; // HWRAP: hexagon whose copies tile the plane, every cell alike; WRAP is the square board only
static int SZ=8,ND=8,NLD=4,NCELL=64,TWIN=33,LL=4; // ND directions, NLD line directions, TWIN = over half the cells, LL = line length
static u64 VALID=~0ULL,NB[64];static int CX[64],CY[64],AT[16][16],LD[4]={0,1,2,7};static std::vector<std::vector<int>> SYM; // SYM: every symmetry as a map of cells
static int DX[8],DY[8];
static int RAY[64][8][8],RL[64][8];
#define OPP(d) (((d)+ND/2)%ND)
static const u64 FA=0x0101010101010101ULL,FH=FA<<7;
static void initTables(){static const int SX[8]={1,1,0,-1,-1,-1,0,1},SY[8]={0,1,1,1,0,-1,-1,-1},HX[6]={1,0,-1,-1,0,1},HY[6]={0,1,1,0,-1,-1};
 ND=HEX?6:8;NLD=HEX?3:4;LD[0]=0;LD[1]=1;LD[2]=2;LD[3]=7;for(int d=0;d<ND;d++){DX[d]=HEX?HX[d]:SX[d];DY[d]=HEX?HY[d]:SY[d];}
 memset(AT,-1,sizeof AT);VALID=0;NCELL=0;int W=HEX?2*SZ+1:SZ; // hexagon: SZ = radius, axial x,y shifted by SZ
 for(int y=0;y<W;y++)for(int x=0;x<W;x++){if(HEX&&abs(x-SZ+y-SZ)>SZ)continue;int c=HEX?NCELL:y*8+x;CX[c]=x;CY[c]=y;AT[y][x]=c;VALID|=BIT(c);NCELL++;}
 TWIN=getenv("LANDT")?atoi(getenv("LANDT")):NCELL/2+1;memset(RL,0,sizeof RL);auto at=[&](int x,int y){if(WRAP){x&=7;y&=7;}if(HWRAP){const int V[3][2]={{2*SZ+1,-SZ},{SZ,SZ+1},{SZ+1,-2*SZ-1}};int a=x-SZ,b=y-SZ;auto in=[&](int a,int b){return abs(a)<=SZ&&abs(b)<=SZ&&abs(a+b)<=SZ;};for(int i=0;i<3&&!in(a,b);i++)for(int g=-1;g<2;g+=2)if(in(a+g*V[i][0],b+g*V[i][1])){a+=g*V[i][0];b+=g*V[i][1];break;}x=a+SZ;y=b+SZ;}return x<0||y<0||x>=W||y>=W?-1:AT[y][x];};
 for(int c=0;c<64;c++){NB[c]=0;if(!(VALID>>c&1))continue;for(int d=0;d<ND;d++){int x=CX[c],y=CY[c],n=0;while(1){x+=DX[d];y+=DY[d];int q=at(x,y);if(q<0||(WRAP&&n==7)||(HWRAP&&n==8))break;RAY[c][d][n++]=q;if(HWRAP){x=CX[q];y=CY[q];}}RL[c][d]=n;if(n&&(HEX||d%2==0))NB[c]|=BIT(RAY[c][d][0]);}}
 SYM.clear();for(int f=0;f<(HWRAP?1:2);f++)for(int t=0;t<(HEX?6:4);t++){std::vector<int> m(64,-1);for(int c=0;c<64;c++)if(VALID>>c&1){int x,y;if(HEX){int q=CX[c]-SZ,s=CY[c]-SZ;if(f)std::swap(q,s);for(int k=0;k<t;k++){int nq=-s,ns=q+s;q=nq;s=ns;}x=q+SZ;y=s+SZ;}else{x=CX[c];y=CY[c];if(f)std::swap(x,y);for(int k=0;k<t;k++){int nx=W-1-y;y=x;x=nx;}}m[c]=AT[y][x];}SYM.push_back(m);}}
static void setBoard(const char*b,int line=4){HEX=b[0]=='h'||b[0]=='t';HWRAP=b[0]=='t';WRAP=b[0]=='w'||b[0]=='x';KING=b[0]=='w';SZ=atoi(b+1);LL=line;initTables();} // "s5" = 5x5, "h2" = hexagon of radius 2, "t4" = the same with joined edges
// A stack of two or more may leave its top or its bottom ring instead of a marker: 0 never, 1 when it jumps, 2 when it moves too. A ring just
// left can't be jumped again in the same turn (S::lk). Set by the input line, see readReal. From the rule study's rules.h, 1 Jan 2027.
static int LEAVE=0;
struct Stk{u64 bits;u8 cell,h;};
static const int MAXS=62;
struct Rule{int kind,T,rings;const char*name;int ta=0;bool real=false;}; // ta: territory option, 3 = a claim on a normal turn needs two controlled stacks outside the region (so one is left after paying), 1 = a claim needs a stack controlled when the turn began, 2 = no single claimed region above 32 cells // kind 0 ordinary, 1 no point for noncapturing marker landing if no stack at turn end, 2 rings x stacks at turn end
static bool ISLE=true; // also claim islands walled only by claimed cells with no stack inside (live rules allow this; rr5.h missed it when no marker elsewhere revealed them)
static thread_local Rule RU={0,24,24,"ord24"};
struct Cnt{int8_t on,t[2],rounds,pl,spent;}; // last-player rounds that start at one seat; t: -1 no turn yet, else had a real action
// What a game counted by the real moves played (RU.real, RR-CANON-R174) keeps: the board at the start of the turn of player lp-1, to tell
// afterwards what kind of turn it was; idle: who had a turn without a real move since the last one that counts (bits 1, 2); soP, soN: the only player with real moves lately (1, 2; 0 none) and their number. line: this turn collapsed a line (1), claimed territory (2).
struct Real{u64 sg,mk;u8 lp,ctl,hd,el,oc,fr,rn,line,idle,soP,soN;};
struct S{u64 m[2],c[2],occ,lk;u8 n,hand[2],elim[2];int8_t win;u8 how;u8 pl;u8 nc;int16_t pt[2];Cnt ct[2];Real rl;Stk st[MAXS]; // nc: noncapturing marker landing this turn; xp/xr: exclusive player and rounds; act0: P1 had a real action this round (-1 none yet)

 S&operator=(const S&o){memcpy((void*)this,&o,offsetof(S,st)+o.n*sizeof(Stk));return *this;}
 S(const S&o){*this=o;} S(){memset((void*)this,0,offsetof(S,st));win=-1;hand[0]=hand[1]=RU.rings;}
};
static inline int top(const Stk&s){return (s.bits>>(s.h-1))&1;}
static inline int capOf(const Stk&s){u64 v=s.bits<<(64-s.h);if(v>>63)v=~v; int k=v?__builtin_clzll(v):64;return k>s.h?s.h:k;}
static inline int findS(const S&s,int c){for(int i=0;i<s.n;i++)if(s.st[i].cell==c)return i;return -1;}
static inline void delS(S&s,int i){s.occ&=~BIT(s.st[i].cell);s.st[i]=s.st[--s.n];}
static inline u64 mix(u64 x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static inline u64 hashS(const S&s,u64 extra=0){u64 h=mix(s.m[0]+0x9e3779b97f4a7c15ULL);h=mix(h^s.m[1]*3);h=mix(h^s.c[0]*5);h=mix(h^s.c[1]*7);
 u64 a=0;for(int i=0;i<s.n;i++)a+=mix(s.st[i].bits*0x9E3779B97F4A7C15ULL+((u64)s.st[i].cell<<8|s.st[i].h)+0x1234567);
 h=mix(h^a);h=mix(h^(s.hand[0]|(u64)s.hand[1]<<8|(u64)s.elim[0]<<16|(u64)s.elim[1]<<24|(u64)(u8)s.win<<32|(u64)s.pl<<40)^(extra<<44)^((u64)s.nc<<60));return h;}
static inline int ringsOn(const S&s,int p){int k=0;for(int i=0;i<s.n;i++){int b=__builtin_popcountll(s.st[i].bits);k+=p?b:s.st[i].h-b;}return k;}
static inline bool ctrl(const S&s,int p){for(int i=0;i<s.n;i++)if(top(s.st[i])==p)return true;return false;}
// what stack k may leave on its space: 1 a marker only, 2 also its top ring, 3 also its bottom ring (the same when all rings have one colour)
static inline int ways(const Stk&k,bool jump){return LEAVE<(jump?1:2)||k.h<2?1:capOf(k)==k.h?2:3;}
// takes the ring that stays off the stack: o 1 top, 2 bottom
static inline int leave(Stk&k,int o){k.h--;int x=o==1?k.bits>>k.h&1:k.bits&1;k.bits=o==1?k.bits&(BIT(k.h)-1):k.bits>>1;return x;}
// any legal move/capture from stack i
static bool hasMove(const S&s,int i){const Stk&k=s.st[i];u64 col=s.c[0]|s.c[1];int cp=capOf(k);
 for(int d=0;d<ND;d++){int n=RL[k.cell][d];for(int j=0;j<n;j++){int q=RAY[k.cell][d][j];if(col>>q&1)break;if(s.occ>>q&1){const Stk&t=s.st[findS(s,q)];if(!(s.lk>>q&1)&&cp>=capOf(t))for(int l=j+1;l<n;l++){int z=RAY[k.cell][d][l];if((col|s.occ)>>z&1)break;if(l+1>=k.h)return true;}break;}if(j+1>=k.h)return true;}}
 return false;}
static bool hasCap(const S&s,int i){const Stk&k=s.st[i];u64 col=s.c[0]|s.c[1];int cp=capOf(k);
 for(int d=0;d<ND;d++){int n=RL[k.cell][d];for(int j=0;j<n;j++){int q=RAY[k.cell][d][j];if(col>>q&1)break;if(s.occ>>q&1){const Stk&t=s.st[findS(s,q)];if(!(s.lk>>q&1)&&cp>=capOf(t))for(int l=j+1;l<n;l++){int z=RAY[k.cell][d][l];if((col|s.occ)>>z&1)break;if(l+1>=k.h)return true;}break;}}}
 return false;}
static inline void addStk(S&s,int cell,int h,u64 bits){if(s.n>=MAXS){fprintf(stderr,"stack overflow\n");exit(9);}s.st[s.n].cell=cell;s.st[s.n].h=h;s.st[s.n].bits=bits;s.n++;s.occ|=BIT(cell);}
static bool bareCanPlace(const S&s){ // no stacks
 u64 col=s.c[0]|s.c[1],mk=s.m[0]|s.m[1]|~VALID;if(!s.hand[0]&&!s.hand[1])return false;
 for(int c=0;c<64;c++)if(!((col|mk)>>c&1))for(int d=0;d<ND;d++)if(RL[c][d]&&!(col>>RAY[c][d][0]&1))return true;return false;}
static void victory(S&s,int actor,bool end=false){if(s.win>=0)return;
 int t0=__builtin_popcountll(s.c[0]),t1=__builtin_popcountll(s.c[1]);
 if(t0>=TWIN){s.win=0;s.how=2;return;} if(t1>=TWIN){s.win=1;s.how=2;return;}
 if(end&&!s.n&&!bareCanPlace(s)){int e0=s.elim[0]+s.hand[0],e1=s.elim[1]+s.hand[1],m0=__builtin_popcountll(s.m[0]),m1=__builtin_popcountll(s.m[1]);
  int w;if(t0!=t1)w=t0>t1?0:1;else if(e0!=e1)w=e0>e1?0:1;else if(m0!=m1)w=m0>m1?0:1;else w=actor;s.win=w;s.how=4;}
}
static inline void passM(S&s,int p,int q){if(s.m[p]>>q&1){s.m[p]&=~BIT(q);s.c[p]|=BIT(q);}else if(s.m[1-p]>>q&1){s.m[1-p]&=~BIT(q);s.m[p]|=BIT(q);}}
// steps
static inline std::string sq(int c){return std::string(1,'a'+CX[c])+char('1'+CY[c]);}
struct Step{char t;u8 a,b,c;}; // P cell n | S | M from to, U leaving the top ring, D the bottom ring | C from target to, t and b likewise | L first,len,startidx(255 all) | E cell | R cell(rep) | K cell(cap elim) | X skip | F
struct Path{Step s[96];int n=0;Path(){}Path(const Path&o){*this=o;}Path&operator=(const Path&o){n=o.n;memcpy((void*)s,o.s,n*sizeof(Step));return *this;}}; // a stack that leaves rings can jump very often
static std::string pstr(const Path&p){std::string o;for(int i=0;i<p.n;i++){const Step&q=p.s[i];if(i)o+=" ; ";switch(q.t){case'P':o+="place "+sq(q.a)+" x"+std::to_string(q.b);break;case'S':o+="skip";break;case'M':case'U':case'D':o+="move "+sq(q.a)+"-"+sq(q.b)+(q.t=='U'?" leaves top":q.t=='D'?" leaves bottom":"");break;case'C':case't':case'b':o+="cap "+sq(q.a)+"x"+sq(q.b)+"-"+sq(q.c)+(q.t=='t'?" leaves top":q.t=='b'?" leaves bottom":"");break;case'L':o+="line "+sq(q.a)+"/"+std::to_string(q.b)+(q.c==255?" all":" seg"+std::to_string(q.c));break;case'E':o+="pay1 "+sq(q.a);break;case'R':o+="claim@"+sq(q.a);break;case'K':o+="paycap "+sq(q.a);break;case'X':o+="skipterr";break;case'F':o+="FE "+sq(q.a);break;case'T':o+="strike "+sq(q.a)+"-"+sq(q.b);break;case'G':o+="slide "+sq(q.a)+"-"+sq(q.b);break;case'B':o+="extract "+sq(q.a);break;}}return o;}
struct HS{std::vector<u64> t;std::vector<uint32_t> g;uint32_t gen=0;size_t mask,cnt=0;HS(int lg=14){t.resize(1ull<<lg);g.assign(1ull<<lg,0);mask=t.size()-1;}
 void clear(){gen++;cnt=0;}
 bool insert(u64 h){if(cnt*2>t.size())grow();size_t i=h&mask;while(g[i]==gen){if(t[i]==h)return false;i=(i+1)&mask;}g[i]=gen;t[i]=h;cnt++;return true;}
 void grow(){std::vector<u64> o;o.reserve(cnt);for(size_t i=0;i<t.size();i++)if(g[i]==gen)o.push_back(t[i]);t.assign(t.size()*2,0);g.assign(t.size(),0);mask=t.size()-1;gen=1;cnt=0;for(u64 h:o)insert(h);}
};
static inline u64 nbT(u64 b){if(WRAP){u64 lr=((b&~FH)<<1)|((b&FH)>>7)|((b&~FA)>>1)|((b&FA)<<7);if(!KING)return lr|(b<<8)|(b>>56)|(b>>8)|(b<<56);u64 h=b|lr;return (h|(h<<8)|(h>>56)|(h>>8)|(h<<56))&~b;}
 if(!HEX)return (((b&~FH)<<1)|((b&~FA)>>1)|(b<<8)|(b>>8))&VALID;u64 r=0;while(b){r|=NB[__builtin_ctzll(b)];b&=b-1;}return r;}
static inline u64 flood(u64 seed,u64 fre){u64 f=seed&fre;while(1){u64 g=(f|nbT(f))&fre;if(g==f)return f;f=g;}}
static inline bool isLoop(u64 m,int c,int d){if(!(m>>c&1))return false;for(int k=0;k<7;k++)if(!(m>>RAY[c][d][k]&1))return false;return true;}
static inline bool lowest(int c,int d){for(int k=0;k<7;k++)if(RAY[c][d][k]<c)return false;return true;}
// Turn enumerator. CB: bool(const S&) return true to stop.
template<class CB> struct Turn{int p;CB&cb;HS&hs;Path path;static constexpr bool tw=false;u64 nodes=0;bool c0=true;u64 limit;bool trunc=false;int e0=0;bool forced=false,blocked=false;
 // tw: only 1-turn A territory wins wanted. need = blockers (markers+collapsed) needed to cut a cell off from the main board (exact for <4)
 static int need(int c){int x=c&7,y=c>>3;int e=(x==0||x==7)+(y==0||y==7);return 4-e;}
 static bool hopeless(const S&s){int b=__builtin_popcountll(s.m[0]|s.m[1]|s.c[0]|s.c[1]);if(b>=4||__builtin_popcountll(s.c[0])>25)return false;bool far=false;for(int i=0;i<s.n;i++){if(s.st[i].bits)return false;if(need(s.st[i].cell)>b)far=true;}return far;}
 int minCap=0;bool skipPlace(const S&s,int q){if(!tw||q>=minCap)return false;int b=__builtin_popcountll(s.m[0]|s.m[1]|s.c[0]|s.c[1])+1;if(b>=4||__builtin_popcountll(s.c[0])>25)return false;for(int i=0;i<s.n;i++)if(need(s.st[i].cell)>b)return true;return false;}
 Turn(int p,CB&cb,HS&hs,u64 lim=~0ULL):p(p),cb(cb),hs(hs),limit(lim){}
 inline void push(char t,int a=0,int b=0,int c=0){Step&q=path.s[path.n++];q.t=t;q.a=a;q.b=b;q.c=c;if(path.n>=96){fprintf(stderr,"path overflow\n");exit(8);}}
 bool fin(S&s){if(s.win<0)victory(s,p,true);
  int e=s.elim[p]-e0,k=0;for(int i=0;i<s.n;i++)k+=top(s.st[i])==p;
  int g=RU.kind==2?(forced?0:e*k):RU.kind==3?(forced?0:e*std::min(k,3)):RU.kind==4?(forced?0:e*std::max(k,1)):e;if(RU.kind==1&&!k&&s.nc)g-=1; s.pt[p]+=g;
  if((s.win<0||s.how>=3)&&s.pt[p]>=RU.T){s.win=p;s.how=1;}
  s.nc=0;s.lk=0;s.pl=1-p;return cb(s,path);}
 bool seen(const S&s,int ph,int cell){nodes++;if(nodes>limit){trunc=true;return true;}return !hs.insert(hashS(s,ph*64+cell+1+(s.lk&&ph<3?mix(s.lk):0)));}
 bool run(const S&s0){hs.clear();c0=ctrl(s0,p);bool any=false;e0=s0.elim[p];forced=false;
  
  bool canMove=false;for(int i=0;i<s0.n&&!canMove;i++)if(top(s0.st[i])==p&&hasMove(s0,i))canMove=true;
  u64 blk=s0.c[0]|s0.c[1]|s0.m[0]|s0.m[1]|~VALID;
  if(s0.hand[p])for(int c=0;c<64;c++){if(blk>>c&1)continue;if(s0.occ>>c&1){S s=s0;int i=findS(s,c);Stk&k=s.st[i];k.bits|=(u64)p<<k.h;k.h++;s.hand[p]--;if(!hasMove(s,i))continue;any=true;push('P',c,1);if(move(s,i))return true;path.n--;}
   else for(int q=1;q<=3&&q<=s0.hand[p];q++){if(skipPlace(s0,q)){any=true;continue;}S s=s0;addStk(s,c,q,p?(BIT(q)-1):0);s.hand[p]-=q;if(!hasMove(s,s.n-1))continue;any=true;push('P',c,q);if(move(s,s.n-1))return true;path.n--;}}
  if(canMove){any=true;push('S');for(int i=0;i<s0.n;i++)if(top(s0.st[i])==p)if(move(s0,i))return true;path.n--;}
  if(!any&&ctrl(s0,p)){blocked=true;bool x=lines(s0);blocked=false;if(x)return true;}
  else if(canRec(s0)){if(rec(s0))return true;{S s=s0;push('S');if(fin(s))return true;path.n--;}}
  else if(!any){S s=s0;push('S');if(fin(s))return true;path.n--;}
  return false;}
 bool canRec(const S&s){if(!s.m[p]||ctrl(s,p))return false;return ringsOn(s,p)>0;}
 bool buried(const Stk&k){u64 b=p?k.bits:~k.bits;return b&(k.h>1?BIT(k.h-1)-1:0);}
 // remove p's bottommost ring from stack i
 void extract(S&s,int i){Stk&k=s.st[i];u64 b=(p?k.bits:~k.bits)&(BIT(k.h)-1);if(!b)return;int j=__builtin_ctzll(b);k.bits=(k.bits&(BIT(j)-1))|((k.bits>>1)&~(BIT(j)-1));k.h--;k.bits&=k.h?(BIT(k.h)-1):0;s.elim[p]++;if(!k.h)delS(s,i);}
 bool afterRec(S&v){victory(v,p);if(v.win>=0)return fin(v);if(seen(v,5,0))return false;return terrRec(v);}
 bool pay(const S&u,const S&pre){for(int i=0;i<pre.n;i++)if(buried(pre.st[i])){int j=findS(u,pre.st[i].cell);if(j<0)continue;S v=u;push('B',pre.st[i].cell);extract(v,j);if(afterRec(v))return true;path.n--;}return false;}
 bool rec(const S&s){bool line=false;u64 bad=s.c[0]|s.c[1]|s.m[0]|s.m[1];
  for(int pass=0;pass<2;pass++){if(pass&&line)break;u64 mm=s.m[p];while(mm){int c=__builtin_ctzll(mm);mm&=mm-1;for(int d=0;d<ND;d++){if(!RL[c][d])continue;int z=RAY[c][d][0];if(bad>>z&1)continue;
    if(s.occ>>z&1){if(!pass)continue;S u=s;u.m[p]&=~BIT(c);push('T',c,z);elimTop(u,findS(u,z));if(pay(u,s))return true;path.n--;continue;}
    u64 m=(s.m[p]&~BIT(c))|BIT(z);bool ln=false;for(int e=0;e<NLD;e++){int a=LD[e],o=OPP(a),nb=0,best=0,cells[12];while(nb<RL[z][o]&&(m>>RAY[z][o][nb]&1))nb++;int nf=0;while(!(WRAP&&nb>=7)&&nf<RL[z][a]&&(m>>RAY[z][a][nf]&1))nf++;for(int j=nb-1;j>=0;j--)cells[best++]=RAY[z][o][j];cells[best++]=z;for(int j=0;j<nf;j++)cells[best++]=RAY[z][a][j];
     if(best<LL)continue;ln=line=true;if(pass)continue;{S u=s;u.m[p]=m;for(int j=0;j<best;j++){u.m[p]&=~BIT(cells[j]);u.c[p]|=BIT(cells[j]);}push('G',c,z,255);victory(u,p);if(u.win>=0){if(fin(u))return true;}else if(pay(u,s))return true;path.n--;}
     if(best>LL)for(int a=0;a+LL<=best;a++){bool has=false;for(int j=a;j<a+LL;j++)has|=cells[j]==z;if(!has)continue;S u=s;u.m[p]=m;for(int j=a;j<a+LL;j++){u.m[p]&=~BIT(cells[j]);u.c[p]|=BIT(cells[j]);}push('G',c,z,a);if(afterRec(u))return true;path.n--;}}
    if(ln)continue;
    if(pass){S u=s;u.m[p]=m;push('G',c,z,254);if(pay(u,s))return true;path.n--;}}}}
  return false;}
 bool terrRec(const S&s){if(s.n&&(RU.ta!=1||c0)){u64 A[2]={0,0};bool act[2]={false,false};u64 B=0;for(int i=0;i<s.n;i++){A[top(s.st[i])]|=BIT(s.st[i].cell);int pc=__builtin_popcountll(s.st[i].bits);if(pc)act[1]=true;if(pc<s.st[i].h)act[0]=true;if(buried(s.st[i]))B|=BIT(s.st[i].cell);}
   int na=act[0]+act[1];u64 col=s.c[0]|s.c[1];u64 done[24];int nd=0;
   if(B)for(int bc=0;bc<3;bc++){if(bc<2&&!s.m[bc])continue;u64 fre=VALID&~(col|(bc<2?s.m[bc]:0));u64 rem=fre;while(rem){u64 r=flood(rem&-rem,fre);rem&=~r;int rep=((r&A[0])!=0)+((r&A[1])!=0);if(rep>=na)continue;if(bc==2&&rep!=1&&!ISLE)continue;if(!(B&~r))continue;if(RU.ta==2&&__builtin_popcountll(r)>32)continue;
     bool dup=false;for(int k=0;k<nd;k++)if(done[k]==r)dup=true;if(dup)continue;if(nd<24)done[nd++]=r;
     S u=s;u64 mk=s.m[0]|s.m[1];u64 bd=nbT(r)&~r&mk;
     for(int i=u.n-1;i>=0;i--)if(r>>u.st[i].cell&1){u.elim[p]+=u.st[i].h;delS(u,i);}
     u.m[0]&=~(r|bd);u.m[1]&=~(r|bd);u.c[p]|=r|bd;u.rl.line|=2;push('R',__builtin_ctzll(r),__builtin_popcountll(r),0);victory(u,p);
     if(u.win>=0){if(fin(u))return true;}else if(pay(u,u))return true;
     path.n--;}}}
  S u=s;return fin(u);}
 void elimTop(S&s,int i){Stk&k=s.st[i];k.h--;k.bits&=k.h?(BIT(k.h)-1):0;s.elim[p]++;if(!k.h)delS(s,i);}
 void elimCap(S&s,int i){int c=capOf(s.st[i]);Stk&k=s.st[i];k.h-=c;k.bits&=k.h?(BIT(k.h)-1):0;s.elim[p]+=c;if(!k.h)delS(s,i);}
 // land; returns true if attacker still present & P-controlled at cell
 bool land(S&s,int i,int z){Stk&k=s.st[i];s.occ&=~BIT(k.cell);k.cell=z;s.occ|=BIT(z);u64 b=BIT(z);if((s.m[0]|s.m[1])&b){s.m[0]&=~b;s.m[1]&=~b;elimTop(s,i);}int j=findS(s,z);return j>=0&&top(s.st[j])==p;}
 bool move(const S&s,int i){const Stk k=s.st[i];u64 col=s.c[0]|s.c[1];if(caps(s,i))return true;
  for(int d=0;d<ND;d++){int n=RL[k.cell][d];for(int o=0,w=ways(k,false);o<w;o++){S t=s;if(!o)t.m[p]|=BIT(k.cell);for(int j=0;j<n;j++){int q=RAY[k.cell][d][j];if((col|s.occ)>>q&1)break;if(j+1>=k.h){S u=t;push("MUD"[o],k.cell,q);int eb=u.elim[p],left=o?leave(u.st[i],o):0;bool ok=land(u,i,q);if(o){addStk(u,k.cell,1,left);u.lk|=BIT(k.cell);}u.nc=u.elim[p]>eb;victory(u,p);if(u.win>=0){if(fin(u))return true;}else{
     if(!seen(u,1,q)){ if(ok){int ii=findS(u,q);if(hasCap(u,ii))if(caps(u,ii))return true;} if(lines(u))return true;}}
     path.n--;} passM(t,p,q);}}}
  return false;}
 bool caps(const S&s,int i){const Stk k=s.st[i];u64 col=s.c[0]|s.c[1];int cp=capOf(k);
  for(int d=0;d<ND;d++){int n=RL[k.cell][d];for(int j=0;j<n;j++){int q=RAY[k.cell][d][j];if(col>>q&1)break;if(!(s.occ>>q&1))continue;
    int ti=findS(s,q);if(s.lk>>q&1||cp<capOf(s.st[ti]))break;
    for(int o=0,w=ways(k,true);o<w;o++){S t=s;if(!o)t.m[p]|=BIT(k.cell);for(int l=0;l<j;l++)passM(t,p,RAY[k.cell][d][l]);
    for(int l=j+1;l<n;l++){int z=RAY[k.cell][d][l];if((col|s.occ)>>z&1)break;if(l+1>=k.h){S u=t;
      int a=findS(u,k.cell),b=findS(u,q);Stk&T=u.st[b];int r=top(T);T.h--;T.bits&=T.h?(BIT(T.h)-1):0;Stk&K=u.st[a];int left=o?leave(K,o):0;K.bits=(K.bits<<1)|r;K.h++;
      u.occ&=~BIT(k.cell);K.cell=z; // move attacker first then remove empties
      if(!T.h){u.occ&=~BIT(q);u.st[b]=u.st[--u.n];if(a==u.n)a=b;}
      u.occ|=BIT(z);if(o){addStk(u,k.cell,1,left);u.lk|=BIT(k.cell);a=findS(u,z);}
      push("Ctb"[o],k.cell,q,z);bool ok=top(u.st[a])==p;if((u.m[0]|u.m[1])>>z&1){u.m[0]&=~BIT(z);u.m[1]&=~BIT(z);elimTop(u,a);int jx=findS(u,z);ok=jx>=0&&top(u.st[jx])==p;}
      victory(u,p);if(u.win>=0){if(fin(u))return true;}
      else if(!seen(u,2,z)){int ii=ok?findS(u,z):-1;if(ok&&hasCap(u,ii)){if(caps(u,ii))return true;}else if(lines(u))return true;}
      path.n--;}
     passM(t,p,z);}}
    break;}}
  return false;}
 bool lines(const S&s){if(tw&&hopeless(s))return false;u64 m=s.m[p];bool found=false;
  for(int e=0;e<NLD;e++){int d=LD[e],o=OPP(d);u64 mm=m;while(mm){int c=__builtin_ctzll(mm);mm&=mm-1;bool loop=WRAP&&isLoop(m,c,d);if(loop){if(!lowest(c,d))continue;}else if(RL[c][o]&&(m>>RAY[c][o][0]&1))continue;int len=1;while(len<=RL[c][d]&&(m>>RAY[c][d][len-1]&1))len++;if(len<LL)continue;found=true;
    auto cellat=[&](int k){if(WRAP)k&=7;return k?RAY[c][d][k-1]:c;};
    {S u=s;for(int k=0;k<len;k++){u64 b=BIT(cellat(k));u.m[p]&=~b;u.c[p]|=b;}u.rl.line|=1;push('L',c,len,255);victory(u,p);if(u.win>=0){if(fin(u))return true;}else if(ctrl(u,p)){for(int i=0;i<u.n;i++)if(top(u.st[i])==p){S v=u;push('E',u.st[i].cell);elimTop(v,i);victory(v,p);if(v.win>=0){if(fin(v))return true;}else if(!seen(v,3,0))if(lines(v))return true;path.n--;}}else if(!seen(u,3,0))if(lines(u))return true;path.n--;}
    if(len>LL)for(int st=0;loop?st<8:st+LL<=len;st++){S u=s;for(int k=st;k<st+LL;k++){u64 b=BIT(cellat(k));u.m[p]&=~b;u.c[p]|=b;}u.rl.line|=1;push('L',c,len,st);victory(u,p);if(u.win>=0){if(fin(u))return true;}else if(!seen(u,3,0))if(lines(u))return true;path.n--;}
  }}
  if(found)return false;return terr(s);}
 bool terr(const S&s){ // optional claims
  if(s.n&&ctrl(s,p)&&(RU.ta!=1||c0)){u64 A[2]={0,0};bool act[2]={false,false};for(int i=0;i<s.n;i++){A[top(s.st[i])]|=BIT(s.st[i].cell);int pc=__builtin_popcountll(s.st[i].bits);if(pc)act[1]=true;if(pc<s.st[i].h)act[0]=true;}
   int na=act[0]+act[1];u64 col=s.c[0]|s.c[1];u64 done[24];int nd=0;
   for(int bc=0;bc<3;bc++){if(bc<2&&!s.m[bc])continue;u64 fre=VALID&~(col|(bc<2?s.m[bc]:0));u64 rem=fre;while(rem){u64 r=flood(rem&-rem,fre);rem&=~r;int rep=((r&A[0])!=0)+((r&A[1])!=0);if(rep>=na)continue;if(bc==2&&rep!=1&&!ISLE)continue;if(!(A[p]&~r))continue;if(RU.ta==3&&__builtin_popcountll(A[p]&~r)<2)continue;if(RU.ta==2&&__builtin_popcountll(r)>32)continue;
     bool dup=false;for(int k=0;k<nd;k++)if(done[k]==r)dup=true;if(dup)continue;if(nd<24)done[nd++]=r;
     S u=s;u64 mk=s.m[0]|s.m[1];u64 bd=nbT(r)&~r&mk;
     for(int i=u.n-1;i>=0;i--)if(r>>u.st[i].cell&1){u.elim[p]+=u.st[i].h;delS(u,i);}
     u.m[0]&=~(r|bd);u.m[1]&=~(r|bd);u.c[p]|=r|bd;u.rl.line|=2;push('R',__builtin_ctzll(r),__builtin_popcountll(r),0);victory(u,p);
     if(u.win>=0){if(fin(u))return true;}else for(int i=0;i<u.n;i++)if(top(u.st[i])==p){S v=u;push('K',u.st[i].cell);elimCap(v,i);victory(v,p);if(v.win>=0){if(fin(v))return true;}else if(!seen(v,4,0))if(terr(v))return true;path.n--;}
     path.n--;}}}
  if(blocked&&!path.n){for(int i=0;i<s.n;i++)if(top(s.st[i])==p){S v=s;elimCap(v,i);push('F',s.st[i].cell);forced=true;if(fin(v))return true;forced=false;path.n--;}return false;}
  S u=s;return fin(u);}
};
static std::string dump(const S&s){std::ostringstream o;auto cells=[&](u64 b){std::string r;for(int c=0;c<64;c++)if(b>>c&1)r+=(r.empty()?"":",")+sq(c);return r.empty()?std::string("-"):r;};
 if(s.win>=0){o<<"W"<<(int)s.win+1<<" ";}else o<<"P"<<(int)s.pl+1<<" ";
 std::vector<std::string> v;for(int i=0;i<s.n;i++){std::string r=sq(s.st[i].cell)+":";for(int k=0;k<s.st[i].h;k++)r+=(s.st[i].bits>>k&1)?'2':'1';v.push_back(r);}std::sort(v.begin(),v.end());
 std::string j;for(auto&x:v)j+=(j.empty()?"":",")+x;o<<(j.empty()?"-":j)<<" "<<cells(s.m[0])<<" "<<cells(s.m[1])<<" "<<cells(s.c[0])<<" "<<cells(s.c[1])<<" "<<(int)s.hand[0]<<","<<(int)s.hand[1]<<" "<<(int)s.elim[0]<<","<<(int)s.elim[1];return o.str();}
static int psq(const std::string&t){return AT[t[1]-'1'][t[0]-'a'];}
static S parse(const std::string&line){std::istringstream i(line);std::string w,st,a,b,c,d,h,e;i>>w>>st>>a>>b>>c>>d>>h>>e;S s;s.pl=w[1]-'1';auto cells=[&](const std::string&t){u64 r=0;if(t=="-")return r;for(size_t k=0;k<t.size();k+=3)r|=BIT(psq(t.substr(k,2)));return r;};
 s.m[0]=cells(a);s.m[1]=cells(b);s.c[0]=cells(c);s.c[1]=cells(d);if(st!="-"){std::istringstream q(st);std::string t;while(std::getline(q,t,',')){u64 bits=0;int hh=t.size()-3;for(int k=0;k<hh;k++)if(t[3+k]=='2')bits|=BIT(k);addStk(s,psq(t),hh,bits);}}
 int x,y;sscanf(h.c_str(),"%d,%d",&x,&y);s.hand[0]=x;s.hand[1]=y;sscanf(e.c_str(),"%d,%d",&x,&y);s.elim[0]=x;s.elim[1]=y;return s;}

// real action (placement, move or jump) available to p at turn start
static bool realAct(const S&s,int p){for(int i=0;i<s.n;i++)if(top(s.st[i])==p&&hasMove(s,i))return true;if(!s.hand[p])return false;u64 blk=s.c[0]|s.c[1]|s.m[0]|s.m[1]|~VALID;
 for(int c=0;c<64;c++){if(blk>>c&1)continue;S t=s;if(s.occ>>c&1){Stk&k=t.st[findS(t,c)];k.bits|=(u64)p<<k.h;k.h++;if(hasMove(t,findS(t,c)))return true;}else for(int q=1;q<=3&&q<=s.hand[p];q++){S u=s;addStk(u,c,q,p?(BIT(q)-1):0);if(hasMove(u,u.n-1))return true;}}return false;}
// a real move available to p at turn start: as realAct, but not a single ring that could only be lost on a marker
static bool realNow(const S&s,int p){for(int i=0;i<s.n;i++)if(top(s.st[i])==p&&hasMove(s,i))return true;if(!s.hand[p])return false;u64 mk=s.m[0]|s.m[1],blk=s.c[0]|s.c[1]|mk|~VALID;
 for(int c=0;c<64;c++){if(blk>>c&1)continue;if(s.occ>>c&1){S t=s;Stk&k=t.st[findS(t,c)];k.bits|=(u64)p<<k.h;k.h++;if(hasMove(t,findS(t,c)))return true;continue;}
  for(int q=1;q<=3&&q<=s.hand[p];q++){S u=s;addStk(u,c,q,p?(BIT(q)-1):0);if(q>1?hasMove(u,u.n-1):hasCap(u,u.n-1))return true;}
  for(int d=0;d<ND;d++)for(int j=0;j<RL[c][d];j++){int q=RAY[c][d][j];if((s.c[0]|s.c[1]|s.occ)>>q&1)break;if(!(mk>>q&1))return true;}}return false;}
// lpsStart for RU.real: a round without a real move ends the game by the stalemate ladder (how 4), three turns with real moves of one player only win it (how 5)
static void realStart(S&s){int p=s.pl;Real&c=s.rl;u8 oc=__builtin_popcountll(s.m[0]|s.m[1]|s.c[0]|s.c[1]);u64 a=0;for(int i=0;i<s.n;i++)a+=mix(s.st[i].bits*0x9E3779B97F4A7C15ULL+((u64)s.st[i].cell<<8|s.st[i].h)+0x1234567);u64 mk=mix(mix(mix(mix(s.m[0]+1)^s.m[1]*3)^s.c[0]*5)^s.c[1]*7);
 if(c.lp!=p+1){if(c.lp){int q=c.lp-1;bool same=a==c.sg;int kd; // 1 real, 2 one ring placed and lost, 3 forced elimination, 4 recovery or pass
   if(s.hand[q]<c.hd)kd=same&&!c.line&&c.hd-s.hand[q]==1&&s.elim[q]-c.el==1&&oc==c.oc?2:1;
   else if(!c.ctl)kd=4;else if(c.fr)kd=c.line&2?1:mk==c.mk&&!same?3:4;else kd=1; // a blocked player's claim is a real move
   if(kd==1){c.idle=0;if(c.soP==q+1)c.soN+=c.soN<100;else c.soP=q+1,c.soN=1;}else{if(kd==3||(kd==2&&c.rn))c.idle=0;else c.idle|=1<<q;if(c.soP==q+1)c.soP=c.soN=0;}}
  int k=0;for(int i=0;i<s.n;i++)k+=top(s.st[i])==p;c.lp=p+1;c.sg=a;c.oc=oc;c.mk=mk;c.hd=s.hand[p];c.el=s.elim[p];c.ctl=k>0;c.rn=realNow(s,p);c.fr=k>0&&!realAct(s,p);c.line=0;}
 int in=(ringsOn(s,0)+s.hand[0]>0)+2*(ringsOn(s,1)+s.hand[1]>0),w=in>>p&1?p:1-p; // w: whose turn it is; nobody waits for a player without rings
 if(c.idle&&in&&!(in&~c.idle)){int t0=__builtin_popcountll(s.c[0]),t1=__builtin_popcountll(s.c[1]),e0=s.elim[0]+s.hand[0],e1=s.elim[1]+s.hand[1],m0=__builtin_popcountll(s.m[0]),m1=__builtin_popcountll(s.m[1]);s.win=t0!=t1?t0<t1:e0!=e1?e0<e1:m0!=m1?m0<m1:1-p;s.how=4;}
 else if(c.soP==w+1&&c.soN>=3&&realNow(s,w)){s.win=w;s.how=5;}}
// the end of an input line, "| real IDLE PLAYER TURNS": the game is counted by real moves, with these counts so far; then "| leave jumps" or "| leave either": rings may stay behind
static void readReal(S&s,const char*rest){LEAVE=strstr(rest," | leave either")?2:strstr(rest," | leave jumps")?1:0;const char*q=strstr(rest," | real ");int i,p,n;if(q&&sscanf(q," | real %d %d %d",&i,&p,&n)==3){RU.real=true;s.rl.idle=i;s.rl.soP=p;s.rl.soN=n;}}
// call at the start of every turn; sets win/how=5 for last player standing after three rounds
static void lpsStart(S&s){if(s.win>=0)return;if(RU.real){realStart(s);return;}int p=s.pl;bool M[2]={ringsOn(s,0)+s.hand[0]>0,ringsOn(s,1)+s.hand[1]>0};if(!M[p])return;bool a=realAct(s,p);
 for(int q=0;q<2;q++){Cnt&c=s.ct[q];if(!c.on)continue;if(c.spent){c.on=0;continue;}
  if(q==p){bool x=c.t[0]==1,y=c.t[1]==1;int o=x==y?-1:x?0:1;c.rounds=o<0?0:o==c.pl?c.rounds+(c.rounds<100):1;c.pl=o;c.t[0]=c.t[1]=-1;}
  if(!M[q]){if(c.pl<0||!M[c.pl]||c.t[c.pl]!=-1){c.on=0;continue;}c.t[0]=c.t[1]=-1;c.spent=c.pl==p;continue;}
  if(c.pl>=0&&!M[c.pl]){c.rounds=0;c.pl=-1;}
  c.t[p]=a;}
 if(!s.ct[p].on){Cnt&c=s.ct[p];c.on=1;c.t[0]=c.t[1]=-1;c.t[p]=a;c.rounds=0;c.pl=-1;c.spent=0;}
 if(a&&!(M[1-p]&&realAct(s,1-p)))for(int q=0;q<2;q++)if(s.ct[q].on&&s.ct[q].pl==p&&s.ct[q].rounds>=3){s.win=p;s.how=5;return;}}
