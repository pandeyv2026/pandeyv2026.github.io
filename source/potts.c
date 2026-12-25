/* Cellular Potts packing of brain-tissue-like cell profiles. usage: potts out.bin seed */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#define W 400
#define H 256
#define MAXC 400
static uint64_t s; static inline uint32_t rnd(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (uint32_t)(s>>16);}
static inline double U(void){ return rnd()/4294967296.0; }
enum {DEN,SPI,BOU,AXO,GLI,MYE,NT};
static int grid[H][W], type[MAXC], area[MAXC], target[MAXC], cx[MAXC], cy[MAXC];
/* contact energies: low glia tension makes ragged shapes, bouton-spine adhesion makes synapses */
static double J[NT][NT];
static double E(int a,int b){ return a==b?0:J[type[a]][type[b]]; }
int main(int c,char**v){
  s=88172645463325252ULL+(uint64_t)atoi(v[2])*7919ULL; for(int i=0;i<50;i++)rnd();
  for(int a=0;a<NT;a++)for(int b=0;b<NT;b++)J[a][b]=(a==GLI||b==GLI)?6.5:15;
  J[GLI][GLI]=7; J[SPI][BOU]=J[BOU][SPI]=2.5; J[DEN][BOU]=J[BOU][DEN]=9; J[BOU][BOU]=17; J[SPI][SPI]=18; for(int a=0;a<NT;a++){J[a][MYE]=J[MYE][a]=26;}
  int n=0; int cnt[NT]={3,14,16,122,8,1}; int ar[NT]={7000,640,1400,300,1150,3500};
  double fx[4]={.17,.83,.50,.52}, fy[4]={.70,.30,.13,.62};
  for(int t=0;t<NT;t++)for(int k=0;k<cnt[t];k++){ type[n]=t; target[n]=(int)(ar[t]*(t==DEN||t==MYE?1:(0.55+0.95*U()*U()+0.35*U())));
     int tries=0; for(;;){ cx[n]=(int)(U()*W); cy[n]=(int)(U()*H); if(t==DEN){cx[n]=(int)(fx[k]*W);cy[n]=(int)(fy[k]*H);} if(t==MYE){cx[n]=(int)(fx[3]*W);cy[n]=(int)(fy[3]*H);}
       int ok=1; for(int m=0;m<n;m++){ double d=hypot(cx[n]-cx[m],cy[n]-cy[m]); double need=0.42*(sqrt(target[n]/M_PI)+sqrt(target[m]/M_PI)); if(d<need)ok=0;} if(ok||++tries>4000||t==DEN||t==MYE)break; }
     n++; }
  /* weighted Voronoi start */
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){ double b=1e18;int bi=0; for(int i=0;i<n;i++){ double r=sqrt(target[i]/M_PI); double d=hypot(x-cx[i],y-cy[i])/r; if(d<b){b=d;bi=i;} } grid[y][x]=bi; area[bi]++; }
  static const int dx[20]={1,-1,0,0,1,1,-1,-1,2,-2,0,0,2,2,-2,-2,1,1,-1,-1}, dy[20]={0,0,1,-1,1,-1,1,-1,0,0,2,-2,1,-1,1,-1,2,-2,2,-2};
  int mcs=520;
  for(int t=0;t<mcs;t++){ double T=t<mcs-14?22:0.01;
    for(long k=0;k<(long)W*H;k++){ int x=rnd()%W,y=rnd()%H; int d=rnd()%8; int X=x+dx[d],Y=y+dy[d]; if(X<0||Y<0||X>=W||Y>=H)continue; int a=grid[y][x],b=grid[Y][X]; if(a==b)continue; if(area[a]<=1)continue;
      double e=0; for(int q=0;q<20;q++){ int xx=x+dx[q],yy=y+dy[q]; if(xx<0||yy<0||xx>=W||yy>=H)continue; int g=grid[yy][xx]; e+=(E(b,g)-E(a,g))*(q<8?1.0:0.5); }
      double la=0.35*300.0/target[a]+0.02, lb=0.35*300.0/target[b]+0.02;
      e+=la*((double)(area[a]-1-target[a])*(area[a]-1-target[a])-(double)(area[a]-target[a])*(area[a]-target[a]));
      e+=lb*((double)(area[b]+1-target[b])*(area[b]+1-target[b])-(double)(area[b]-target[b])*(area[b]-target[b]));
      if(e<=0||U()<exp(-e/T)){ grid[y][x]=b; area[a]--; area[b]++; } } }
  FILE*f=fopen(v[1],"wb"); int hd[3]={W,H,n}; fwrite(hd,4,3,f); fwrite(type,4,n,f); fwrite(grid,4,W*H,f); fclose(f); printf("%d cells\n",n); return 0; }
