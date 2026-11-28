/* Drishyam shared page figures:
   - boots any canvas.drish-cv with the receipt→cache schematic (Manim-style 2D)
   - reveals .fig-in blocks and triggers .drish-draw stroke animation on scroll
   Both respect prefers-reduced-motion (static, fully drawn). */
(function(){
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* reveal-on-scroll — fail-open, no IntersectionObserver:
     below-fold figures get .pre (hidden); a scroll check + a 300ms interval
     remove it as figures enter the viewport. Interval stops when all revealed. */
  const figs=[...document.querySelectorAll('.fig-in')];
  let pending=0;
  if(!RM && figs.length){
    const vh=innerHeight;
    figs.forEach(f=>{
      const r=f.getBoundingClientRect();
      if(r.top>vh*0.86){f.classList.add('pre');pending++}
      else f.classList.add('in');
    });
    if(pending>0){
      const check=()=>{
        let left=0;
        figs.forEach(f=>{
          if(!f.classList.contains('in')){
            const r=f.getBoundingClientRect();
            if(r.top<vh*0.9){f.classList.add('in');f.classList.remove('pre')}
            else left++;
          }
        });
        pending=left;
        if(pending===0){removeEventListener('scroll',check);clearInterval(tick)}
      };
      const tick=setInterval(check,300);
      addEventListener('scroll',check,{passive:true});
    }
  }else{
    figs.forEach(f=>f.classList.add('in'));
  }

  /* receipt→cache schematic canvas */
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const hash=i=>{const x=Math.sin(i*127.1+311.7)*43758.5453;return x-Math.floor(x)};
  const LIT=Array.from({length:256},(_,i)=>hash(i+3));
  function rr(c,x,y,w,h,r){c.beginPath();c.moveTo(x+r,y);c.arcTo(x+w,y,x+w,y+h,r);c.arcTo(x+w,y+h,x,y+h,r);c.arcTo(x,y+h,x,y,r);c.arcTo(x,y,x+w,y,r);c.closePath()}
  document.querySelectorAll('canvas.drish-cv').forEach(cv=>{
    const g=cv.getContext('2d'); if(!g) return;
    const DPR=Math.min(devicePixelRatio||1,2);
    let W=0;
    function size(){
      const w=cv.clientWidth||520,h=Math.round(w*.78);
      cv.style.height=h+'px';
      cv.width=Math.round(w*DPR);cv.height=Math.round(h*DPR);
      W=w;
    }
    function receipt(c,x,y,w,h,dev){
      rr(c,x,y,w,h,8);c.fillStyle='#f7f4ea';c.fill();c.lineWidth=1.5;c.strokeStyle='#e4dfcd';c.stroke();
      const rows=[[.10,'h','GOLDEN MERCHANT'],[.22,'m','2017-04-08 · 13:22'],[.34,'b','IMPORTED BEER   7.80'],[.46,'b','TONIC WATER     1.95'],[.58,'d',''],[.70,'h','TOTAL  1,005.11'],[.84,'m','GST INCLUDED']];
      rows.forEach(([fy,kind,txt])=>{
        const ty=y+fy*h, lit=fy<=dev;
        c.strokeStyle=c.fillStyle=lit?(kind==='m'?'#5e5d59':'#141413'):'#b9b3a0';
        if(kind==='d'){c.setLineDash([4,3]);c.lineWidth=1;c.beginPath();c.moveTo(x+10,ty);c.lineTo(x+w-10,ty);c.stroke();c.setLineDash([]);return}
        c.font=(kind==='h'||kind==='b'?'700 ':'500 ')+Math.max(8,Math.round(w*.036))+'px "JetBrains Mono",monospace';
        c.fillText(txt,x+10,ty);
      });
    }
    function draw(now){
      const cyc=RM?99:(now/1000)%5.2;
      const dev=RM?1.2:Math.min(1.2,cyc/2.2*1.2);
      const scanF=RM?-1:(cyc<2.4?cyc/2.4:1);
      g.setTransform(DPR,0,0,DPR,0,0);
      g.clearRect(0,0,W,cv.clientHeight||400);
      const m=Math.max(12,Math.round(W*.028));
      const rw=Math.round(W*.40),rx=m,ry=m+Math.round((cv.clientHeight||400)*.05),rh=Math.round((cv.clientHeight||400)*.72);
      const H=cv.clientHeight||400;
      receipt(g,rx,ry,rw,rh,dev);
      if(scanF>=0&&scanF<1){
        const sy=ry+scanF*rh;
        g.fillStyle='rgba(124,92,214,.12)';g.fillRect(rx,sy-8,rw,16);
        g.fillStyle='#7c5cd6';g.fillRect(rx,sy-1,rw,2);
      }
      const ax=rx+rw+Math.round(m*.6),ay=ry+Math.round(rh*.45),aw=Math.max(16,Math.round(W*.045));
      g.strokeStyle='#87867f';g.lineWidth=1.5;
      g.beginPath();g.moveTo(ax,ay);g.lineTo(ax+aw,ay);g.stroke();
      g.beginPath();g.moveTo(ax+aw,ay);g.lineTo(ax+aw-6,ay-4);g.lineTo(ax+aw-6,ay+4);g.closePath();g.fillStyle='#87867f';g.fill();
      const gw=W-ax-aw-m, cell=Math.max(3,Math.floor(Math.min(gw/16,(rh*.78)/16))-2);
      const gx=ax+aw+Math.round((gw-16*cell)/2),gy=ry+Math.round((rh-16*cell)/2);
      for(let i=0;i<256;i++){
        const cxi=i%16,cyi=(i/16)|0;
        const th=.15+LIT[i]*.85;
        const a=clamp((dev-th)/.25,0,1);
        g.fillStyle=a>0?'rgba(124,92,214,'+(0.22+.78*a).toFixed(2)+')':'#e8e6dc';
        g.fillRect(gx+cxi*cell,gy+cyi*cell,cell-2,cell-2);
      }
      g.fillStyle='#5e5d59';g.font='500 '+Math.max(8,Math.round(W*.022))+'px "JetBrains Mono",monospace';
      g.fillText('RECEIPT · ONE PASS',rx,ry+rh+m+4);
      g.fillText('CACHE · 256 VECTORS',gx,gy+16*cell+m+4);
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
  });
})();