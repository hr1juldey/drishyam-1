/* Drishyam walkthrough player — ported 1:1 from the validated prototype
   (Downloads/drishyam.html), with three.js bundled instead of CDN-imported.
   Architecture laws kept: measured sub-viewport GL region (card can never
   overlap the canvas), corner-projection binary-search camera fit re-derived
   per resize/aspect, continuous monotone scroll-scrubbed camera path,
   font-gated canvas textures, graceful no-WebGL fallback. */
import * as THREE from 'three';

/* ============================ helpers ============================ */
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const sm=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)};
const easeOut=t=>1-Math.pow(1-t,3);
const $=id=>document.getElementById(id);
const RMq=matchMedia('(prefers-reduced-motion: reduce)');
const reduced=()=>RMq.matches;

const CH=[
 {kick:'STEP 1 / 6 — LOOK',claim:'One pass over the paper.',body:'The encoder reads the receipt top to bottom, once. Everything it sees is written into 256 token vectors — the expensive look, and it never happens twice.',foot:'1 encoder pass · 896×896 · frozen tower'},
 {kick:'STEP 2 / 6 — CACHE',claim:'The look is written down.',body:'The 256 vectors are cached. Every question from here on reads the cache instead of the image. Cross-question agreement is exact — delta 0.0000, measured.',foot:'cache write · 1 receipt → unlimited questions · 3.81× faster'},
 {kick:'STEP 3 / 6 — ASK',claim:'Questions arrive as text.',body:'"Does the total read 1,005.11?" — each question is tokenized and attends to the cache: threads reach from the question into the receipt\'s stored vectors.',foot:'questions never touch the encoder'},
 {kick:'STEP 4 / 6 — SCORE',claim:'Every option, one pass.',body:'The decoder scores No and Yes in parallel — one forward pass. The bars carry their own verdicts: 0.020 against 0.980.',foot:'non-autoregressive slot decode · 1 pass per question'},
 {kick:'STEP 5 / 6 — CALIBRATE',claim:'Confidence gets honest.',body:'Raw scores are temperature-scaled per answer type, fitted on held-out validation. The reliability strip stays nearly flat — ECE 0.0203 on the official pool.',foot:'T_noul · T_choice · T_score · 15-bin ECE'},
 {kick:'STEP 6 / 6 — VERDICT',claim:'A typed answer, with its confidence.',body:'YES · p = 0.980 — and this claim was true. Measured on 2,166 claims over the official SROIE test pool: 95.89% accuracy, AUC 0.9878, ECE 0.0203. Wrong answers stay published.',foot:'drishyam v5-A · 270M params · one RTX 3060 · 6 min of real paper'}
];
const LABELS=['LOOK','CACHE','ASK','SCORE','CALIBRATE','VERDICT'];

/* ============================ DOM ============================ */
const wrap=$('player'),stage=$('stage'),stagebox=$('stagebox'),dimEl=$('dim'),narr=$('narr'),canvas=$('gl'),scrub=$('scrub'),fallback=$('fallback');
const nWrap=$('nbodyWrap'),nKick=$('nKick'),nClaim=$('nClaim'),nBody=$('nBody'),nFoot=$('nFoot'),countEl=$('count');
const prevB=$('prev'),nextB=$('next'),playB=$('play'),hit=$('hit'),fill=$('fill'),thumb=$('thumb'),pread=$('pread');

let L={w:0,h:0,left:0,cw:0,ch:0};
let scene3d=null;
let baseF=14;

/* scrubber labels / ticks */
{
  const labs=$('labels'),ticks=$('ticks');
  LABELS.forEach((t,i)=>{
    const b=document.createElement('button');b.type='button';b.className='lab';b.textContent=(i+1)+' '+t;
    b.style.left=(i*20)+'%';b.style.transform=i===0?'none':i===5?'translateX(-100%)':'translateX(-50%)';
    b.addEventListener('click',()=>{b.blur();goto(i)});labs.appendChild(b);
    const k=document.createElement('i');k.className='tick';k.style.left=(i*20)+'%';ticks.appendChild(k);
  });
}
const labEls=[...document.querySelectorAll('.lab')];
const PLAY_SVG='<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><polygon points="3,1.5 12.5,7 3,12.5" fill="currentColor"/></svg>';
const PAUSE_SVG='<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="2.5" y="2" width="3" height="10" fill="currentColor"/><rect x="8.5" y="2" width="3" height="10" fill="currentColor"/></svg>';

/* ============================ layout ============================ */
function applyFont(){
  let f=baseF;narr.style.setProperty('--f',f+'px');
  for(let i=0;i<10&&narr.scrollHeight>narr.clientHeight+1&&f>10;i++){f-=.5;narr.style.setProperty('--f',f+'px')}
}
function layout(){
  const bw=stagebox.clientWidth,bh=stagebox.clientHeight;
  if(bw<=0||bh<=0)return;
  /* full-bleed within the page grid: the stage spans the same justified edges
     as the hero/bands (stagebox padding is the shared --page-pad).
     Stage size is CSS (width/height:100% of the padded box) — JS only measures. */
  const iw=stage.clientWidth,ih=stage.clientHeight;
  const compact=iw<760;
  stage.classList.toggle('compact',compact);
  baseF=clamp(iw/80,11.5,15);applyFont();
  if(compact){
    /* scene fills the stage; narration is a bottom sheet over it */
    canvas.style.left='0px';canvas.style.width=iw+'px';canvas.style.height=ih+'px';
    fallback.style.left='0px';fallback.style.height=ih+'px';
    scrub.style.left='12px';
    L={w:iw,h:ih,left:0,cw:iw,ch:ih};
  }else{
    const cardW=narr.offsetWidth;
    const left=Math.round(Math.max(.26*iw,16+cardW+24));
    const SCR=76;
    L={w:iw,h:ih,left,cw:iw-left,ch:ih-SCR};
    canvas.style.left=left+'px';canvas.style.width=L.cw+'px';canvas.style.height=L.ch+'px';
    fallback.style.left=left+'px';fallback.style.height=L.ch+'px';
    scrub.style.left=left+'px';
  }
  if(scene3d){scene3d.setCompact(compact);scene3d.resize(L.cw,L.ch)}
}
new ResizeObserver(()=>layout()).observe(stagebox);
addEventListener('resize',layout);

/* ============================ scroll mapping + tween ============================ */
const wrapTop=()=>wrap.getBoundingClientRect().top+scrollY;
const scrollable=()=>wrap.offsetHeight-innerHeight;
const yForP=p=>wrapTop()+clamp(p,0,5)/5*scrollable();
let tw=null;
function cancelTween(){if(tw){cancelAnimationFrame(tw.id);tw=null}}
function tweenTo(y,dur=900,k=null){
  cancelTween();
  const y0=scrollY;
  if(reduced()||dur<=0||Math.abs(y-y0)<1){scrollTo(0,y);return}
  const t0=performance.now();
  const me={id:0,k};tw=me;
  const step=now=>{
    if(tw!==me)return;
    const t=Math.min(1,(now-t0)/dur);
    const e=t<.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2;
    scrollTo(0,y0+(y-y0)*e);
    if(t<1)me.id=requestAnimationFrame(step);else tw=null;
  };
  me.id=requestAnimationFrame(step);
}
let ci=0;
function goto(k){k=clamp(k,0,5);tweenTo(yForP(k),1000,k)}
const baseIdx=()=>tw&&tw.k!=null?tw.k:ci;
const inPlayer=()=>{const r=wrap.getBoundingClientRect(),vh=innerHeight;return r.top<=vh*.6&&r.bottom>=vh*.4};

/* controls */
prevB.addEventListener('click',()=>{prevB.blur();stopPlay();goto(baseIdx()-1)});
nextB.addEventListener('click',()=>{nextB.blur();stopPlay();goto(baseIdx()+1)});
$('go').addEventListener('click',()=>tweenTo(wrapTop(),1100));
let playing=false,playClock=0;
function setPlayIcon(){playB.innerHTML=playing?PAUSE_SVG:PLAY_SVG;playB.setAttribute('aria-label',playing?'Pause walkthrough':'Play walkthrough')}
function stopPlay(){if(playing){playing=false;setPlayIcon()}}
playB.addEventListener('click',()=>{
  playB.blur();
  if(playing){stopPlay();return}
  playing=true;playClock=0;setPlayIcon();
  if(ci>=5)goto(0);
});
setPlayIcon();
addEventListener('wheel',()=>{cancelTween();stopPlay()},{passive:true});
addEventListener('touchstart',()=>{cancelTween();stopPlay()},{passive:true});

/* scrubber drag / click */
let drag=false;
const fracOf=e=>{const r=hit.getBoundingClientRect();return clamp((e.clientX-r.left)/r.width,0,1)};
hit.addEventListener('pointerdown',e=>{drag=true;stopPlay();try{hit.setPointerCapture(e.pointerId)}catch(_){}tweenTo(yForP(fracOf(e)*5),700)});
hit.addEventListener('pointermove',e=>{if(!drag)return;cancelTween();scrollTo(0,yForP(fracOf(e)*5))});
const endDrag=()=>{drag=false};
hit.addEventListener('pointerup',endDrag);hit.addEventListener('pointercancel',endDrag);

/* keyboard on the slider itself (focus the track, then arrows step) */
hit.addEventListener('keydown',e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=baseIdx();
  if(e.key==='ArrowRight'||e.key==='ArrowUp'){e.preventDefault();stopPlay();if(k<5)goto(k+1)}
  else if(e.key==='ArrowLeft'||e.key==='ArrowDown'){e.preventDefault();stopPlay();if(k>0)goto(k-1)}
  else if(e.key==='Home'){e.preventDefault();stopPlay();goto(0)}
  else if(e.key==='End'){e.preventDefault();stopPlay();goto(5)}
});

/* keyboard */
addEventListener('keydown',e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const t=e.target;
  if(t&&(t.isContentEditable||/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)))return;
  if(!inPlayer())return;
  const isSpace=e.code==='Space'||e.key===' ';
  if(isSpace&&t&&t.closest&&t.closest('button,a'))return;
  if(isSpace||e.key==='ArrowRight'){
    const k=baseIdx();
    if(k>=5){if(isSpace){e.preventDefault();tweenTo($('numbers').getBoundingClientRect().top+scrollY,1000)}return}
    e.preventDefault();stopPlay();goto(k+1);
  }else if(e.key==='ArrowLeft'){
    e.preventDefault();stopPlay();goto(baseIdx()-1);
  }
});

/* ============================ chapter caption ============================ */
let shown=-1,swapTimer=0;
function setChapter(i){
  if(i===shown)return;
  const first=shown<0;shown=i;ci=i;
  labEls.forEach((l,j)=>l.classList.toggle('on',j===i));
  prevB.disabled=i===0;nextB.disabled=i===5;
  const apply=()=>{
    const c=CH[shown];
    nKick.textContent=c.kick;nClaim.textContent=c.claim;nBody.textContent=c.body;nFoot.textContent=c.foot;
    countEl.textContent=(shown+1)+' / 6';
    applyFont();nWrap.classList.remove('swap');
  };
  clearTimeout(swapTimer);
  if(first||reduced()){apply();return}
  nWrap.classList.add('swap');swapTimer=setTimeout(apply,150);
}

/* ============================ main loop ============================ */
let Ps=0,last=performance.now(),time=0,lastAria=-1;
function frame(now){
  requestAnimationFrame(frame);
  const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;
  const rect=wrap.getBoundingClientRect(),vh=innerHeight;
  const entry=clamp(1-rect.top/vh,0,1);
  const exit=clamp((vh-rect.bottom)/(vh*.5),0,1);
  const vis=entry>0&&exit<1;
  const rm=reduced();
  const mount=rm?(entry>.5&&exit<.5?1:0):entry*(1-exit);
  stage.style.opacity=mount.toFixed(3);
  stage.style.transform=rm?'none':'translateY('+((1-entry)*40).toFixed(1)+'px)';
  stage.classList.toggle('off',mount<.05);
  dimEl.style.opacity=(rm?(mount>0?.06:0):.07*entry*(1-exit)).toFixed(3);
  if(!vis)return;

  const S=clamp(-rect.top/Math.max(1,scrollable()),0,1);
  const Pt=S*5;
  if(rm)Ps=Pt;else Ps+=(Pt-Ps)*(1-Math.exp(-5*dt));
  if(Math.abs(Pt-Ps)<1e-4)Ps=Pt;
  Ps=clamp(Ps,0,5);
  if(!rm)time+=dt;

  if(playing&&!drag){
    playClock+=dt;
    if(playClock>=3.5){playClock=0;const k=baseIdx();if(k>=5)stopPlay();else goto(k+1)}
  }

  setChapter(clamp(Math.floor(Ps+.35),0,5));
  fill.style.transform='scaleX('+(Ps/5).toFixed(4)+')';
  thumb.style.left=((Ps/5)*100).toFixed(2)+'%';
  pread.textContent='P '+Ps.toFixed(2)+' / 5.00';
  if(Math.abs(Ps-lastAria)>.02){hit.setAttribute('aria-valuenow',Ps.toFixed(2));lastAria=Ps}
  if(scene3d)scene3d.update(Ps,time,rm);
}

/* deterministic hook: drive N fixed-dt frames without rAF — for throttled
   environments and automated verification. Invisible in real use. */
window.__step=(n,dt)=>{dt=dt||(1/60);for(let i=0;i<n;i++)frame(last+(i+1)*dt);last+=n*(dt)};
requestAnimationFrame(frame);

/* ============================ three.js scene ============================ */
async function boot3d(){
  await Promise.race([
    Promise.all([document.fonts.load('700 40px "JetBrains Mono"'),document.fonts.load('400 40px "JetBrains Mono"'),document.fonts.load('500 40px "JetBrains Mono"')]).catch(()=>{}),
    new Promise(r=>setTimeout(r,1800))
  ]);
  let renderer;
  try{renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'})}
  catch(e){fallback.style.display='flex';return}
  renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));
  renderer.setClearColor(0x101010,1);

  const scene=new THREE.Scene();
  scene.background=new THREE.Color(0x101010);
  scene.fog=new THREE.Fog(0x141413,16,40);
  const FOV=32;
  const camera=new THREE.PerspectiveCamera(FOV,1.4,.1,80);

  /* lights */
  scene.add(new THREE.AmbientLight(0xffffff,.3));
  const key=new THREE.DirectionalLight(0xfff1dc,2.2);key.position.set(-4,9,8);scene.add(key);
  const hemaLight=new THREE.PointLight(0x7c5cd6,20,9,2);hemaLight.position.set(3.3,2.6,1.2);scene.add(hemaLight);

  /* floor */
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(120,120),new THREE.MeshBasicMaterial({color:0x101010}));
  floor.rotation.x=-Math.PI/2;floor.position.y=-.002;scene.add(floor);
  const grid=new THREE.GridHelper(120,120,0x1f1f1d,0x1a1a19);grid.position.y=0;scene.add(grid);

  /* texture helpers */
  const MONO=(w,s)=>w+' '+s+'px "JetBrains Mono", ui-monospace, Menlo, monospace';
  const rr=(c,x,y,w,h,r)=>{c.beginPath();c.moveTo(x+r,y);c.arcTo(x+w,y,x+w,y+h,r);c.arcTo(x+w,y+h,x,y+h,r);c.arcTo(x,y+h,x,y,r);c.arcTo(x,y,x+w,y,r);c.closePath()};
  const maxAniso=renderer.capabilities.getMaxAnisotropy();
  const mkTex=(w,h,draw)=>{
    const c=document.createElement('canvas');c.width=w;c.height=h;
    draw(c.getContext('2d'),w,h);
    const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=maxAniso;return t;
  };
  const darkPanel=(c,w,h,r,border,bw)=>{rr(c,bw/2,bw/2,w-bw,h-bw,r);c.fillStyle='#141413';c.fill();c.lineWidth=bw;c.strokeStyle=border;c.stroke()};

  /* ---------- RECEIPT ---------- */
  const RW=3.1,RH=4.3,RTW=620,RTH=860;
  const drawReceipt=(c,W,H,ink,bg)=>{
    c.clearRect(0,0,W,H);
    if(bg){rr(c,2,2,W-4,H-4,26);c.fillStyle='#f7f4ea';c.fill();c.lineWidth=3;c.strokeStyle='#e4dfcd';c.stroke()}
    c.fillStyle=ink;c.strokeStyle=ink;
    const dash=y=>{c.setLineDash([10,8]);c.lineWidth=3;c.beginPath();c.moveTo(40,y);c.lineTo(W-40,y);c.stroke();c.setLineDash([])};
    c.textAlign='center';c.font=MONO(700,46);c.fillText('GOLDEN MERCHANT',W/2,112);
    c.font=MONO(400,28);c.fillText('2017-04-08 13:22',W/2,178);c.fillText('THAMBIPILLOO 5',W/2,222);
    dash(264);
    c.font=MONO(500,26);
    c.textAlign='left';c.fillText('IMPORTED BEER 24X330ML',44,334);c.fillText('2 x 3.90',44,376);
    c.textAlign='right';c.fillText('7.80',W-44,376);
    c.textAlign='left';c.fillText('TONIC WATER 1X1L',44,454);c.fillText('1 x 1.95',44,496);
    c.textAlign='right';c.fillText('1.95',W-44,496);
    dash(546);
    c.font=MONO(700,44);c.textAlign='left';c.fillText('TOTAL',44,626);c.textAlign='right';c.fillText('1,005.11',W-44,626);
    dash(676);
    c.textAlign='center';c.font=MONO(500,26);c.fillText('GST INCLUDED',W/2,740);
  };
  const recGroup=new THREE.Group();recGroup.position.set(-6.4,2.35,0);recGroup.rotation.set(-.04,.2,0);scene.add(recGroup);
  const recBaseMat=new THREE.MeshBasicMaterial({map:mkTex(RTW,RTH,(c,w,h)=>drawReceipt(c,w,h,'#8f8a78',true)),transparent:true,alphaTest:.02});
  const recBase=new THREE.Mesh(new THREE.PlaneGeometry(RW,RH),recBaseMat);recGroup.add(recBase);
  const litTex=mkTex(RTW,RTH,(c,w,h)=>drawReceipt(c,w,h,'#141413',false));
  litTex.wrapS=litTex.wrapT=THREE.ClampToEdgeWrapping;
  const recLitMat=new THREE.MeshBasicMaterial({map:litTex,transparent:true,depthWrite:false});
  const recLit=new THREE.Mesh(new THREE.PlaneGeometry(RW,RH),recLitMat);recLit.position.z=.012;recLit.renderOrder=2;recGroup.add(recLit);
  const scanMat=new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:.95,depthWrite:false});
  const scanGlowMat=new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:.16,depthWrite:false});
  const scan=new THREE.Mesh(new THREE.PlaneGeometry(RW+.1,.04),scanMat);scan.position.z=.03;scan.renderOrder=3;recGroup.add(scan);
  const scanGlow=new THREE.Mesh(new THREE.PlaneGeometry(RW+.1,.32),scanGlowMat);scanGlow.position.z=.02;scanGlow.renderOrder=3;recGroup.add(scanGlow);

  /* ---------- CACHE LATTICE ---------- */
  const hash=i=>{const x=Math.sin(i*127.1+311.7)*43758.5453;return x-Math.floor(x)};
  const N=256,CX0=3.3,CZ0=-1.8,SP=.27;
  const cubeGeo=new THREE.BoxGeometry(.24,.24,.24);
  const cubeMat=new THREE.MeshStandardMaterial({color:0xffffff,roughness:.55,metalness:.1,emissive:0x1a1430,emissiveIntensity:1});
  const cubes=new THREE.InstancedMesh(cubeGeo,cubeMat,N);
  cubes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);cubes.frustumCulled=false;
  const px=new Float32Array(N),pz=new Float32Array(N),rnd=new Float32Array(N),ph=new Float32Array(N),dly=new Float32Array(N),flash=new Float32Array(N);
  for(let i=0;i<N;i++){
    const ix=i%16,iz=(i/16)|0;
    px[i]=CX0+(ix-7.5)*SP;pz[i]=CZ0+(iz-7.5)*SP;rnd[i]=hash(i+1);ph[i]=hash(i+1000)*6.283;
    dly[i]=(iz/15)*.7+(ix/15)*.3;
    cubes.setColorAt(i,new THREE.Color(0x241d3a));
  }
  scene.add(cubes);
  const dimC=new THREE.Color(0x241d3a),litC=new THREE.Color(0x9a8dd0),tmpC=new THREE.Color(),dummy=new THREE.Object3D();
  const cubeRestY=i=>-.13+(.25+rnd[i]*.55);

  /* ---------- QUESTION TOKENS ---------- */
  const QTXT=['Q1 · total reads 1,005.11?','Q2 · date reads 2017-04-08?','Q3 · company reads GOLDEN?'];
  const QY=[3.1,2.3,1.5],QW=2.9,QH=.62,QZ=.8,QX0=-3.4,QX1=-.2;
  const qMeshes=QTXT.map(t=>{
    const m=new THREE.Mesh(new THREE.PlaneGeometry(QW,QH),new THREE.MeshBasicMaterial({map:mkTex(600,128,(c,w,h)=>{darkPanel(c,w,h,22,'#3a3a37',4);c.fillStyle='#f0eee6';c.font=MONO(500,34);c.textAlign='center';c.textBaseline='middle';c.fillText(t,w/2,h/2+2)}),transparent:true,opacity:0}));
    m.visible=false;scene.add(m);return m;
  });

  /* ---------- ATTENTION THREADS ---------- */
  const threads=[];
  for(let q=0;q<3;q++){
    const targets=[(q*37+11)%N,(q*53+97)%N,(q*29+201)%N];
    targets.forEach((ci2,j)=>{
      const curve=new THREE.QuadraticBezierCurve3(new THREE.Vector3(),new THREE.Vector3(),new THREE.Vector3(px[ci2],cubeRestY(ci2)+.12,pz[ci2]));
      const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(25*3),3));
      const line=new THREE.Line(geo,new THREE.LineBasicMaterial({color:0xf0eee6,transparent:true,opacity:.32}));line.frustumCulled=false;line.visible=false;scene.add(line);
      const ball=new THREE.Mesh(new THREE.SphereGeometry(.05,10,10),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:1}));ball.visible=false;scene.add(ball);
      threads.push({q,curve,line,ball,cube:ci2,seed:hash(q*10+j+5)});
    });
  }

  /* ---------- BARS ---------- */
  const BZ=1.2,BH_NO=.02*2.6,BH_YES=.98*2.6;
  const barNo=new THREE.Mesh(new THREE.BoxGeometry(.8,1,.8),new THREE.MeshStandardMaterial({color:0x2b2840,roughness:.6,emissive:0x120f20}));
  const barYes=new THREE.Mesh(new THREE.BoxGeometry(.8,1,.8),new THREE.MeshStandardMaterial({color:0x7c5cd6,roughness:.4,emissive:0x7c5cd6,emissiveIntensity:.35}));
  barNo.position.set(5.3,0,BZ);barYes.position.set(6.45,0,BZ);barNo.visible=barYes.visible=false;scene.add(barNo,barYes);
  const mkLabel=t=>{
    const m=new THREE.Mesh(new THREE.PlaneGeometry(1.5,.5),new THREE.MeshBasicMaterial({map:mkTex(384,128,(c,w,h)=>{darkPanel(c,w,h,20,'#3a3a37',4);c.fillStyle='#f0eee6';c.font=MONO(700,52);c.textAlign='center';c.textBaseline='middle';c.fillText(t,w/2,h/2+3)}),transparent:true,opacity:0}));
    m.visible=false;scene.add(m);return m;
  };
  const lblNo=mkLabel('No 0.020'),lblYes=mkLabel('Yes 0.980');

  /* ---------- TEMPERATURE DIAL ---------- */
  const dial=new THREE.Mesh(new THREE.PlaneGeometry(2.2,1.65),new THREE.MeshBasicMaterial({map:mkTex(440,330,(c,w,h)=>{
    darkPanel(c,w,h,26,'#3a3a37',4);
    c.textAlign='center';c.textBaseline='alphabetic';c.fillStyle='#8a887f';c.font=MONO(400,28);c.fillText('fitted on val',w/2,52);
    const cx=w/2,cy=196,r=100,a1=Math.PI+Math.PI*.47;
    c.lineCap='round';c.lineWidth=18;c.strokeStyle='#2a2a28';c.beginPath();c.arc(cx,cy,r,Math.PI,2*Math.PI);c.stroke();
    c.strokeStyle='#7c5cd6';c.beginPath();c.arc(cx,cy,r,Math.PI,a1);c.stroke();
    c.strokeStyle='#f0eee6';c.lineWidth=6;c.beginPath();c.moveTo(cx,cy);c.lineTo(cx+Math.cos(a1)*(r-24),cy+Math.sin(a1)*(r-24));c.stroke();
    c.fillStyle='#f0eee6';c.beginPath();c.arc(cx,cy,9,0,7);c.fill();
    c.font=MONO(700,54);c.fillText('T = 1.21',cx,290);
  }),transparent:true,opacity:0}));
  dial.position.set(3.2,2.7,.9);dial.visible=false;scene.add(dial);

  /* ---------- STAMP ---------- */
  const stamp=new THREE.Mesh(new THREE.PlaneGeometry(2.6,1.65),new THREE.MeshBasicMaterial({map:mkTex(640,406,(c,w,h)=>{
    darkPanel(c,w,h,40,'#3f7d4e',10);
    c.textAlign='center';c.textBaseline='alphabetic';
    c.fillStyle='#6fbf86';c.font=MONO(700,170);c.fillText('YES',w/2,205);
    c.fillStyle='#f0eee6';c.font=MONO(500,48);c.fillText('p = 0.980',w/2,282);
    c.fillStyle='#8a887f';c.font=MONO(400,34);c.fillText('measured · true',w/2,343);
  }),transparent:true,opacity:0}));
  stamp.position.set(5.9,4.7,1.2);stamp.visible=false;scene.add(stamp);

  /* ---------- CAMERA PATH (from per-chapter content boxes) ---------- */
  const BOX=[
    {cx:-6.4,cy:2.35,hw:1.75,hh:2.25,zf:.3,zb:-.3,el:.10},
    {cx:2.0,cy:.45,hw:3.7,hh:.6,zf:.3,zb:-3.9,el:.42},
    {cx:2.2,cy:1.75,hw:3.95,hh:1.85,zf:1.0,zb:-3.9,el:.36},
    {cx:4.6,cy:1.65,hw:2.9,hh:1.75,zf:1.7,zb:.4,el:.24},
    {cx:4.7,cy:1.8,hw:2.8,hh:1.9,zf:1.7,zb:.4,el:.22},
    {cx:4.8,cy:2.8,hw:2.9,hh:2.9,zf:1.7,zb:.4,el:.18}
  ];
  const PAD=1.12;
  const probe=new THREE.PerspectiveCamera(FOV,1,.1,80);
  const v3=new THREE.Vector3();
  function fit(b,aspect){
    probe.aspect=aspect;probe.updateProjectionMatrix();
    const T=new THREE.Vector3(b.cx,b.cy,(b.zf+b.zb)/2),d=new THREE.Vector3(0,Math.sin(b.el),Math.cos(b.el));
    const corners=[];
    for(const sx of[-1,1])for(const sy of[-1,1])for(const z of[b.zf,b.zb])corners.push(new THREE.Vector3(b.cx+sx*b.hw,b.cy+sy*b.hh,z));
    let lo=2,hi=80;
    for(let it=0;it<40;it++){
      const mid=(lo+hi)/2;
      probe.position.copy(T).addScaledVector(d,mid);probe.lookAt(T);probe.updateMatrixWorld(true);
      let m=0;for(const c of corners){v3.copy(c).project(probe);m=Math.max(m,Math.abs(v3.x),Math.abs(v3.y))}
      if(m<=1/PAD)hi=mid;else lo=mid;
    }
    return{T,pos:T.clone().addScaledVector(d,hi)};
  }
  let posCurve=null,tgtCurve=null;
  function buildPath(){
    const asp=camera.aspect,P=[],T=[];
    BOX.forEach(b=>{const f=fit(b,asp);P.push(f.pos);T.push(f.T)});
    posCurve=new THREE.CatmullRomCurve3(P,false,'centripetal');
    tgtCurve=new THREE.CatmullRomCurve3(T,false,'centripetal');
  }

  /* ---------- update ---------- */
  const tmpT=new THREE.Vector3(),tmpV=new THREE.Vector3();
  let cShift=0;
  function setCompact(v){cShift=v?1.35:0}
  function update(P,time,rm){
    /* camera: one continuous monotone path, smoothstep within each segment */
    const seg=Math.min(4,Math.floor(P)),t=P-seg,u=(seg+t*t*(3-2*t))/5;
    posCurve.getPoint(u,camera.position);tgtCurve.getPoint(u,tmpT);
    if(cShift){camera.position.y+=cShift;tmpT.y+=cShift}
    if(!rm){camera.position.x+=Math.sin(time*.07)*.05;camera.position.y+=Math.sin(time*.05)*.03}
    camera.lookAt(tmpT);

    /* receipt */
    const f=sm(0,.8,P);
    const op=(1-.72*sm(.55,.9,P))*(1-sm(1.0,1.3,P));
    recGroup.visible=op>.01;
    if(recGroup.visible){
      recBaseMat.opacity=op;recLitMat.opacity=op;
      recLit.visible=f>.002;
      if(recLit.visible){recLit.scale.y=f;recLit.position.y=(RH/2)*(1-f);litTex.repeat.set(1,f);litTex.offset.set(0,1-f)}
      const sc=(1-sm(.8,.95,P))*sm(.0,.06,P);
      scan.visible=scanGlow.visible=sc>.01;
      scan.position.y=scanGlow.position.y=RH/2-f*RH;
      scanMat.opacity=.95*sc*op;scanGlowMat.opacity=.16*sc*op;
    }

    /* threads (tokens first so threads can track them) */
    const tokA=sm(1.45,1.8,P)*(1-sm(2.85,3.25,P));
    for(let i=0;i<3;i++){
      const e=easeOut(sm(1.45+i*.06,2.0+i*.06,P));
      const m=qMeshes[i];m.visible=tokA>.005;
      if(m.visible){m.position.set(QX0+(QX1-QX0)*e,QY[i],QZ);m.material.opacity=tokA}
    }
    flash.fill(0);
    const thA=sm(1.8,2.2,P)*(1-sm(3.0,3.5,P));
    for(const th of threads){
      const on=thA>.005;th.line.visible=th.ball.visible=on;
      if(!on)continue;
      const m=qMeshes[th.q],cv=th.curve;
      cv.v0.set(m.position.x+QW/2,m.position.y,QZ);
      cv.v1.set((cv.v0.x+cv.v2.x)/2,Math.max(cv.v0.y,cv.v2.y)+.9,(cv.v0.z+cv.v2.z)/2);
      const pts=cv.getPoints(24),arr=th.line.geometry.attributes.position.array;
      for(let k=0;k<pts.length;k++){arr[k*3]=pts[k].x;arr[k*3+1]=pts[k].y;arr[k*3+2]=pts[k].z}
      th.line.geometry.attributes.position.needsUpdate=true;
      th.line.material.opacity=.32*thA;
      const tt=(time*.4+th.seed)%1;
      cv.getPoint(tt,tmpV);th.ball.position.copy(tmpV);th.ball.material.opacity=thA;
      if(tt>.85)flash[th.cube]=Math.max(flash[th.cube],Math.sin((tt-.85)/.15*Math.PI)*.8*thA);
    }

    /* lattice */
    cubes.visible=P>.4;
    if(cubes.visible){
      for(let i=0;i<N;i++){
        const r=sm(0,1,(P-(.45+dly[i]*.45))/.55);
        const y=-.13+r*(.25+rnd[i]*.55);
        const s=1+(rm?0:.02*Math.sin(time*.7+ph[i]))*r;
        dummy.position.set(px[i],y,pz[i]);dummy.scale.setScalar(s);dummy.updateMatrix();cubes.setMatrixAt(i,dummy.matrix);
        let lv=r*(.3+.55*rnd[i])+(rm?0:.06*Math.sin(time*1.1+ph[i])*r)+flash[i];
        tmpC.copy(dimC).lerp(litC,clamp(lv,0,1));cubes.setColorAt(i,tmpC);
      }
      cubes.instanceMatrix.needsUpdate=true;cubes.instanceColor.needsUpdate=true;
    }

    /* bars + labels */
    const br=sm(2.6,3.2,P);
    barNo.visible=barYes.visible=lblNo.visible=lblYes.visible=br>.002;
    if(br>.002){
      const hN=Math.max(BH_NO*br,.001),hY=Math.max(BH_YES*br,.001);
      barNo.scale.y=hN;barNo.position.y=hN/2;barYes.scale.y=hY;barYes.position.y=hY/2;
      lblNo.position.set(5.3,BH_NO*br+.45,BZ);lblYes.position.set(6.45,BH_YES*br+.45,BZ);
      lblNo.material.opacity=lblYes.material.opacity=br;
    }

    /* dial */
    const da=sm(3.55,3.95,P)*(1-.55*sm(4.6,4.9,P));
    dial.visible=da>.005;
    if(dial.visible){dial.material.opacity=da;dial.scale.setScalar(.92+.08*sm(3.55,3.95,P))}

    /* stamp */
    const sa=sm(4.6,5.0,P);
    stamp.visible=sa>.005;
    if(stamp.visible){stamp.material.opacity=sa;stamp.scale.setScalar(.6+.4*easeOut(sa))}

    renderer.render(scene,camera);
  }
  function resize(w,h){
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();buildPath();
  }
  scene3d={update,resize,setCompact};
  if(L.cw>0)resize(L.cw,L.ch);
}

layout();
setChapter(0);
boot3d().catch(()=>{fallback.style.display='flex'});

/* ============================ hero schematic (2D, Manim-style) ============================ */
(function(){
  const cv=$('heroCv'); if(!cv) return;
  const g=cv.getContext('2d'); if(!g) return;
  const DPR=Math.min(devicePixelRatio||1,2);
  const hash=i=>{const x=Math.sin(i*127.1+311.7)*43758.5453;return x-Math.floor(x)};
  const LIT=Array.from({length:256},(_,i)=>hash(i+3));
  let W=0,H=0;
  function size(){
    const w=cv.clientWidth||560,h=Math.round(w*.8);
    cv.style.height=h+'px';
    cv.width=Math.round(w*DPR);cv.height=Math.round(h*DPR);
    W=w;H=h;
  }
  function rr(c,x,y,w,h,r){c.beginPath();c.moveTo(x+r,y);c.arcTo(x+w,y,x+w,y+h,r);c.arcTo(x+w,y+h,x,y+h,r);c.arcTo(x,y+h,x,y,r);c.arcTo(x,y,x+w,y,r);c.closePath()}
  function receipt(c,x,y,w,h,dev){
    rr(c,x,y,w,h,10);c.fillStyle='#f7f4ea';c.fill();c.lineWidth=1.5;c.strokeStyle='#e4dfcd';c.stroke();
    const rows=[[.10,'h','GOLDEN MERCHANT'],[.20,'m','2017-04-08 · 13:22'],[.27,'m','THAMBIPILLOO 5'],[.36,'d',''],[.44,'b','IMPORTED BEER        7.80'],[.54,'b','TONIC WATER          1.95'],[.63,'d',''],[.72,'h','TOTAL  1,005.11'],[.85,'m','GST INCLUDED']];
    const undeveloped='#b9b3a0',muted='#5e5d59';
    rows.forEach(([fy,kind,txt])=>{
      const ty=y+fy*h, lit=fy<=dev;
      c.strokeStyle=c.fillStyle=lit?(kind==='m'?muted:'#141413'):undeveloped;
      if(kind==='d'){c.setLineDash([4,3]);c.lineWidth=1;c.beginPath();c.moveTo(x+10,ty);c.lineTo(x+w-10,ty);c.stroke();c.setLineDash([]);return}
      c.font=(kind==='h'||kind==='b'?'700 ':'500 ')+Math.max(9,Math.round(w*.034))+'px "JetBrains Mono",monospace';
      c.fillText(txt,x+12,ty);
    });
  }
  function draw(now){
    const rm=reduced();
    const cyc=(now/1000)%5.2;
    const dev=rm?1.2:Math.min(1.2,cyc/2.2*1.2);           /* develop over 2.2s, hold, fade, repeat */
    const scanF=rm?-1:(cyc<2.4?cyc/2.4:1);
    g.setTransform(DPR,0,0,DPR,0,0);
    g.clearRect(0,0,W,H);
    const m=Math.max(14,Math.round(W*.03));
    /* receipt (left) */
    const rw=Math.round(W*.40),rx=m,ry=m+Math.round(H*.05),rh=Math.round(H*.72);
    receipt(g,rx,ry,rw,rh,dev);
    if(scanF>=0&&scanF<1){
      const sy=ry+scanF*rh;
      g.fillStyle='rgba(124,92,214,.12)';g.fillRect(rx,sy-8,rw,16);
      g.fillStyle='#7c5cd6';g.fillRect(rx,sy-1,rw,2);
    }
    /* arrow */
    const ax=rx+rw+Math.round(m*.7),ay=ry+Math.round(rh*.45),aw=Math.max(18,Math.round(W*.05));
    g.strokeStyle='#87867f';g.lineWidth=1.5;
    g.beginPath();g.moveTo(ax,ay);g.lineTo(ax+aw,ay);g.stroke();
    g.beginPath();g.moveTo(ax+aw,ay);g.lineTo(ax+aw-6,ay-4);g.lineTo(ax+aw-6,ay+4);g.closePath();g.fillStyle='#87867f';g.fill();
    /* cache grid (right, 16x16 = 256 vectors) */
    const gw=W-ax-aw-m, cell=Math.max(4,Math.floor(Math.min(gw/16,(rh*.78)/16))-2);
    const gx=ax+aw+Math.round((gw-16*cell)/2),gy=ry+Math.round((rh-16*cell)/2);
    for(let i=0;i<256;i++){
      const cxi=i%16,cyi=(i/16)|0;
      const th=.15+LIT[i]*.85;
      const a=clamp((dev-th)/.25,0,1);
      g.fillStyle=a>0?'rgba(124,92,214,'+(0.22+.78*a).toFixed(2)+')':'#e8e6dc';
      g.fillRect(gx+cxi*cell,gy+cyi*cell,cell-2,cell-2);
    }
    /* captions */
    g.fillStyle='#5e5d59';g.font='500 '+Math.max(9,Math.round(W*.023))+'px "JetBrains Mono",monospace';
    g.fillText('RECEIPT · 896×896 · ONE PASS',rx,ry+rh+m+6);
    g.fillText('CACHE · 256 VECTORS',gx,gy+16*cell+m+6);
  }
  function frame(now){
    requestAnimationFrame(frame);
    if(cv.clientWidth===0)return;
    if(cv.clientWidth!==W)size();
    draw(now);
  }
  new ResizeObserver(()=>size()).observe(cv);
  size();
  requestAnimationFrame(frame);
})();
