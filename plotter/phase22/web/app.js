'use strict';
const workspace = document.querySelector('#workspace');
const ns = 'http://www.w3.org/2000/svg';
const palette = ['#08766c', '#ad5736', '#445d9b', '#9d4d78', '#6a7926'];
const modeNames = {pure:'純粋な線', structure:'構造', motion:'運筆', finished:'完成見本'};
const presets = {legacy:'従来',precise:'精密',natural:'自然',relaxed:'ゆったり',expressive:'表情豊か',faithful:'筆跡に忠実'};
const controlNames = {variation:'揺らぎ強度',stroke_variation:'筆画',component_variation:'構成要素',
  size_variation:'大きさ',aspect_variation:'縦横比',slant_variation:'傾き',spacing_variation:'字間',
  baseline_variation:'基準線',correlation:'隣接字の相関',pressure_variation:'筆圧',
  speed_variation:'速度',neatness:'整形'};
let info, epoch=0, activePlayer=null;

const el = (name,attrs={},text) => {
  const n=document.createElement(name);
  for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
  if (text!==undefined) n.textContent=text;
  return n;
};
const sv = (name,attrs={}) => {
  const n=document.createElementNS(ns,name);
  for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
  return n;
};
const button = (label, attrs={}, fn) => { const b=el('button',{type:'button',...attrs},label); if(fn)b.onclick=fn; return b; };
function field(label,input){
  const wrap=el('label',{class:'field'});wrap.append(el('span',{class:'label'},label),input);return wrap;
}
function select(items){
  const node=el('select');for(const [id,name] of Object.entries(items))node.append(el('option',{value:id},name));
  return node;
}
function panel(title,content){
  const box=el('section',{class:'panel'});box.append(el('h3',{},title),content);return box;
}
async function api(path,payload){
  const r=await fetch(path,payload===undefined?{}:{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!r.ok){const d=await r.json();throw Error(d.error||r.statusText);}
  return r.json();
}
function status(node,message,error=false){node.textContent=message;node.classList.toggle('error',error);}
async function task(node,action){
  if(node.dataset.busy==='true')return;
  const ticket=epoch;node.dataset.busy='true';status(node,'ストロークを計算しています…');
  try{await action(()=>ticket===epoch);if(ticket===epoch && node.textContent==='ストロークを計算しています…')status(node,'');}
  catch(e){if(ticket===epoch)status(node,e.message,true);}
  finally{node.dataset.busy='false';}
}
const pt = p=>p.map(x=>Number(x.toFixed(6))).join(',');
const path = c=>'M '+pt(c[0][0])+' '+c.map(s=>'C '+s.slice(1).map(pt).join(' ')).join(' ');
const each = d=>d.glyphs.flatMap(g=>g.strokes.map((s,j)=>({g,s,j,c:s.curve_parameters.segments})));
function svgBase(d){
  const [w,h]=d.coordinate_system.size;
  const svg=sv('svg',{xmlns:ns,viewBox:`0 0 ${w} ${h}`,width:w,height:h,role:'img','aria-label':'生成ストローク'});
  const meta=sv('metadata');meta.textContent=JSON.stringify({source:d.source,model:d.model_sha256,phase22:d.phase22,phase23:d.phase23,phase24:d.phase24,phase25:d.phase25,phase26:d.phase26,phase27:d.phase27,phase28:d.phase28,phase29:d.phase29});svg.append(meta);
  svg.append(sv('rect',{width:w,height:h,fill:'#ffffff'}));return svg;
}
function purePath(c,style={}){
  return sv('path',{d:path(c),stroke:'#000000','stroke-width':3.2,fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...style});
}
function structure(svg,doc,g,j,s,c){
  const parts=doc.component_groups?.[g.character]||[];
  const order=parts.findIndex(p=>p.stroke_indexes.includes(j));
  const color=palette[Math.max(0,order)%palette.length];
  const layer=sv('g',{'data-role':'structure'});
  const label=sv('title');
  label.textContent=`${g.character} · 第${s.stroke_order}画${order<0?'':` · ${parts[order].element} ${parts[order].position}`}`;
  layer.append(label);
  svg.append(layer);
  for(const segment of c){
    layer.append(sv('polyline',{points:segment.map(pt).join(' '),fill:'none',stroke:color,'stroke-width':.7,opacity:.7}));
    for(const p of segment.slice(1,3))layer.append(sv('rect',{x:p[0]-1.5,y:p[1]-1.5,width:3,height:3,fill:color}));
  }
  const a=c[0][0], b=c.at(-1)[3];
  layer.append(sv('circle',{cx:a[0],cy:a[1],r:2.5,fill:color}),
    sv('circle',{cx:b[0],cy:b[1],r:2.6,fill:'#fff',stroke:color,'stroke-width':1.2}));
  const n=sv('text',{x:a[0]+3,y:a[1]-4,fill:color,'font-size':8});
  n.textContent=s.stroke_order;layer.append(n);
  const string=purePath(c,{stroke:color,'stroke-width':1.1});
  const len=string.getTotalLength?.()||0;
  if(len){
    const q=string.getPointAtLength(.52*len), r=string.getPointAtLength(.60*len);
    const angle=Math.atan2(r.y-q.y,r.x-q.x)*180/Math.PI;
    layer.append(sv('path',{d:'M -3,-3 L 3,0 L -3,3 Z',fill:color,transform:`translate(${q.x},${q.y}) rotate(${angle})`}));
  }
}
function centerSvg(d,annotate=false){
  const svg=svgBase(d);
  for(const {g,s,j,c} of each(d)){
    svg.append(purePath(c,{'data-stroke-id':s.stroke_id,'data-track':'center'}));
    if(annotate)structure(svg,d,g,j,s,c);
  }
  return svg;
}
const machineKey = m=>m==='a1'?'a1':'gesture';
function inkTone(dose){
  const k=Math.max(.45,Math.min(1,.52+dose*.63));
  return 'rgb('+[33,43,55].map(c=>Math.round(252-(252-c)*k)).join(',')+')';
}
function inkSvg(d,m,mode,colorBy){
  const svg=svgBase(d), factor=109/m.em_mm;
  if(mode==='finished')svg.querySelector('rect').setAttribute('fill','#fcfbf7');
  for(const phase of m.timeline){
    if(phase.phase!=='stroke')continue;
    for(let i=1;i<phase.xy_mm.length;i++){
      const w=(phase.ink_width_mm[i]+phase.ink_width_mm[i-1])/2*factor;
      if(w<=0)continue;
      let color=inkTone(phase.ink_deposition_normalized[i]);
      if(mode==='motion' && colorBy!=='ink'){
        const fraction=colorBy==='force'?phase.pen_force_n[i]/1.3:phase.xy_speed_mm_s[i]/64;
        color=`hsl(${210-190*Math.max(0,Math.min(1,fraction))},75%,38%)`;
      }
      const [a,b]=[phase.xy_mm[i-1],phase.xy_mm[i]].map(p=>p.map(v=>v*factor));
      svg.append(sv('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color,'stroke-width':w,
        'stroke-linecap':'round','data-time':phase.time_s[i],'data-track':'ink'}));
    }
  }
  return svg;
}
function activeSample(m,t){
  let lo=0,hi=m.timeline.length-1;
  while(lo<hi){const mid=(lo+hi)>>1;if(m.timeline[mid].time_s.at(-1)<t)lo=mid+1;else hi=mid;}
  const p=m.timeline[lo];let i=0,j=p.time_s.length-1;
  while(i<j){const mid=Math.ceil((i+j)/2);if(p.time_s[mid]<=t)i=mid;else j=mid-1;}
  return [p,i];
}
function serialize(svg){
  const s=svg.cloneNode(true);s.removeAttribute('style');
  s.querySelectorAll('[data-cursor]').forEach(n=>n.remove());
  return new XMLSerializer().serializeToString(s);
}
function download(blob,filename){
  const url=URL.createObjectURL(blob), a=el('a',{href:url,download:filename});a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);
}
async function png(svg){
  const blob=new Blob([serialize(svg)],{type:'image/svg+xml'}), url=URL.createObjectURL(blob);
  try{
    const img=new Image();img.src=url;await img.decode();
    const canvas=el('canvas');
    const scale=Math.min(2,3600/Math.max(img.width,img.height));
    canvas.width=Math.max(1,Math.round(img.width*scale));canvas.height=Math.max(1,Math.round(img.height*scale));
    const ctx=canvas.getContext('2d');ctx.fillStyle='#ffffff';ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(img,0,0,canvas.width,canvas.height);
    canvas.toBlob(b=>{if(b)download(b,'plotter.png');},'image/png');
  } finally {URL.revokeObjectURL(url);}
}

function player(container,initialMode='pure',loadMotion=payload=>api('/api/motion',payload)){
  const box=el('section',{class:'card'}), top=el('div',{class:'board-top'}), modes=el('div',{class:'segmented'});
  const stage=el('div',{class:'stage'}), transport=el('div',{class:'transport'});
  const live=el('output',{},'0.00 s'), seek=el('input',{type:'range',min:0,max:1,step:.01,value:0,'aria-label':'時間'});
  const speed=select({'.25':'0.25×','.5':'0.5×','1':'1×','2':'2×','4':'4×'});speed.value='1';speed.setAttribute('aria-label','再生速度');
  const machine=select({gesture:'理想運筆',a1:'A1 mini 制約'});machine.setAttribute('aria-label','運筆方式');
  const colorBy=select({speed:'速度で着色',force:'荷重で着色',ink:'インク濃度'});colorBy.setAttribute('aria-label','着色');
  const infoBox=el('div',{id:'motion-detail'}), summary=el('div',{class:'meta'}), exports=el('div',{class:'exports'});
  const viewKey=el('div',{class:'view-key'});
  const message=el('div',{class:'status',role:'status'});
  let mode=initialMode,d=null, request=null, motion=null, svg=null, frame=0, playing=false, fetching=null, zoom=1, t=Infinity;
  let tracks=[], cursor=null, chartModel=null, chartCursor=null;
  const metrics=el('div',{class:'telemetry'});
  infoBox.append(metrics);
  function choose(k){
    mode=k;
    colorBy.hidden=k!=='motion';
    for(const b of modes.children){
      const selected=b.dataset.mode===k;
      b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));
    }
  }
  for(const [k,label] of Object.entries(modeNames)){
    modes.append(button(label,{'data-mode':k},()=>task(message,async ok=>{
      if((k==='motion'||k==='finished')&&d)await ensureMotion();
      if(ok()){choose(k);draw();}
    })));
  }
  choose(mode);top.append(modes,colorBy);
  const play=button('再生',{class:'action'},()=>task(message,async ok=>{
    if(!d)return;
    if(playing){pause();return;}
    await ensureMotion();if(!ok())return;
    if(!Number.isFinite(t)||t>=current().stats.seconds)t=0;
    playing=true;play.textContent='一時停止';draw();
    let start=performance.now();
    const update=now=>{
      if(!playing)return;
      t=Math.min(current().stats.seconds,t+(now-start)*Number(speed.value)/1000);start=now;updateFrame();
      if(t<current().stats.seconds)frame=requestAnimationFrame(update);else pause();
    };
    frame=requestAnimationFrame(update);
  }));
  const reset=button('先頭',{class:'plain'},()=>{pause();if(motion){t=0;updateFrame();}});
  transport.append(play,reset,seek,live,speed,machine);
  seek.oninput=()=>{if(motion){pause();t=Number(seek.value);updateFrame();}};
  machine.onchange=()=>{pause();if(motion){t=Infinity;draw();}};
  colorBy.onchange=()=>draw();
  function pause(){playing=false;cancelAnimationFrame(frame);play.textContent='再生';}
  function current(){return motion?.[machineKey(machine.value)];}
  async function ensureMotion(){
    if(motion)return;
    if(!request)return;
    if(!fetching){
      const payload=request;
      fetching=loadMotion(payload).then(res=>{if(request===payload)motion=res.motion;}).finally(()=>fetching=null);
    }
    await fetching;
    if(!motion)throw Error('文章が変更されました。もう一度操作してください。');
  }
  function telemetry(m,p,i,time){
    metrics.replaceChildren();
    for(const s of [
      `理想 ${motion.gesture.stats.seconds.toFixed(2)} s / A1 mini ${motion.a1.stats.seconds.toFixed(2)} s`,
      `筆画 ${p.stroke_index+1} / ${m.strokes.length}`,
      `${{stroke:'筆記',lift:'離脱',approach:'接近',travel:'空中移動',dwell:'待機'}[p.phase]||p.phase} · ${p.contact[i]?'接地':'非接地'}`,
      `XY ${p.xy_mm[i].map(v=>v.toFixed(2)).join(', ')} mm`,
      `Z ${p.z_command_mm[i].toFixed(2)} / ${p.z_predicted_mm[i].toFixed(2)} mm`,
      `${p.xy_speed_mm_s[i].toFixed(1)} mm/s · ${p.pen_force_n[i].toFixed(2)} N · 幅 ${p.ink_width_mm[i].toFixed(2)} mm`
    ])metrics.append(el('span',{},s));
    if(chartModel!==m){
      chartModel=m;
      while(infoBox.children.length>1)infoBox.lastElementChild.remove();
      const plot=sv('svg',{viewBox:'0 0 600 80',class:'trace',role:'img','aria-label':'速度、荷重、Z予測の時系列'});
      const samples=m.timeline.flatMap(phase=>phase.time_s.map((stamp,j)=>[stamp,phase.xy_speed_mm_s[j],phase.pen_force_n[j],phase.z_predicted_mm[j]]));
      const length=m.stats.seconds;
      const speedMax=Math.max(...Object.values(motion).flatMap(x=>[x.stats.peak_draw_speed_mm_s,x.stats.peak_air_speed_mm_s]));
      const forceMax=Math.max(...Object.values(motion).map(x=>x.stats.peak_force_n));
      [[1,Math.max(1,speedMax),'#2076a0'],[2,Math.max(.1,forceMax),'#b45c36'],[3,1.4,'#178174']].forEach(([col,scale,ink])=>{
        const trace=samples.filter((_,k)=>k%Math.max(1,Math.floor(samples.length/600))===0)
          .map(row=>[600*row[0]/length,76-65*(row[col]+(col===3?.65:0))/scale].join(',')).join(' ');
        plot.append(sv('polyline',{points:trace,stroke:ink,'stroke-width':1.3,fill:'none'}));
      });
      chartCursor=sv('path',{stroke:'#333','stroke-width':1});plot.append(chartCursor);
      const table=el('table',{class:'motion-summary','aria-label':'理想運筆とA1 mini制約の比較'});
      const row=(parent,values,header)=>{
        const tr=el('tr');
        values.forEach((value,i)=>tr.append(el(header||!i?'th':'td',header?{scope:'col'}:!i?{scope:'row'}:{},value)));
        parent.append(tr);
      };
      const head=el('thead'), body=el('tbody');
      row(head,['シミュレーション','総時間 (s)','平均筆記速度 (mm/s)','最大荷重 (N)'],true);
      for(const [key,label] of [['gesture','理想運筆'],['a1','A1 mini 制約']]){
        const stats=motion[key].stats;
        row(body,[label,stats.seconds.toFixed(2),stats.avg_draw_speed_mm_s.toFixed(1),stats.peak_force_n.toFixed(2)],false);
      }
      table.append(head,body);
      infoBox.append(plot,el('div',{class:'view-key'},'青＝速度 ／ 橙＝荷重 ／ 緑＝Z予測。Zの数値は指令／予測。'),table);
    }
    chartCursor.setAttribute('d',`M ${600*time/m.stats.seconds},0 V 80`);
  }
  function draw(){
    if(!d)return;
    const m=current();
    svg=(mode==='motion'||mode==='finished')&&m?inkSvg(d,m,mode,colorBy.value):centerSvg(d,mode==='structure');
    const key=mode==='structure'?'数字＝筆順 ／ ●＝始点 ／ ○＝終点 ／ ■＝Bézier制御点 ／ 矢印＝方向 ／ 色＝構成要素':
      mode==='motion'?({speed:'低速の青から高速の橙。線幅はシミュレーション値。',force:'低荷重の青から高荷重の橙。線幅はシミュレーション値。',ink:'濃淡はシミュレーションしたインク付着。'}[colorBy.value]):'';
    viewKey.textContent=key;viewKey.hidden=!key;
    svg.style.width=(zoom*95)+'%';
    cursor=sv('circle',{r:2.8,fill:'#c65927',visibility:'hidden','data-cursor':'1'});svg.append(cursor);
    stage.replaceChildren(svg);
    tracks=[...svg.querySelectorAll('[data-track]')];
    if(m){
      seek.max=m.stats.seconds;seek.disabled=false;updateFrame();
    }else{
      seek.disabled=true;live.value='0.00 s';infoBox.style.display='none';
    }
  }
  function updateFrame(){
    const m=current();if(!m||!svg)return;
    const end=m.stats.seconds,currentTime=Math.min(end,t);
    seek.value=currentTime;live.value=currentTime.toFixed(2)+' s';
    const [p,i]=activeSample(m,currentTime);
    const finished=currentTime>=end;
    const ratio=p.phase==='stroke'?p.distance_mm[i]/p.distance_mm.at(-1):p.phase==='lift'||p.phase==='dwell'?1:0;
    for(let j=0;j<tracks.length;j++){
      const path=tracks[j];
      if(path.dataset.track==='ink'){
        path.setAttribute('visibility',finished||Number(path.dataset.time)<=currentTime?'visible':'hidden');
      }else{
        const show=finished||j<p.stroke_index||(j===p.stroke_index&&ratio>0);
        path.setAttribute('visibility',show?'visible':'hidden');
        if(show&&!finished&&j===p.stroke_index&&ratio<1){
          const length=path.getTotalLength();path.setAttribute('stroke-dasharray',`${length*ratio} ${length+1}`);
        }else path.removeAttribute('stroke-dasharray');
      }
    }
    if(mode==='structure')for(const n of svg.querySelectorAll('[data-role=structure]'))n.setAttribute('visibility',finished?'visible':'hidden');
    const f=109/m.em_mm;
    for(const [k,v] of Object.entries({cx:p.xy_mm[i][0]*f,cy:p.xy_mm[i][1]*f,visibility:finished?'hidden':'visible'}))cursor.setAttribute(k,v);
    infoBox.style.display='block';telemetry(m,p,i,currentTime);
  }
  exports.append(
    button('−',{class:'plain','aria-label':'縮小'},()=>{zoom=Math.max(.5,zoom-.25);draw();}),
    button('+',{class:'plain','aria-label':'拡大'},()=>{zoom=Math.min(3,zoom+.25);draw();}),
    button('SVG保存',{class:'plain'},()=>{if(svg)download(new Blob([serialize(svg)],{type:'image/svg+xml'}),'plotter.svg');}),
    button('JSON保存',{class:'plain'},()=>{if(d)download(new Blob([JSON.stringify(motion?{document:d,motion}:d,null,2)],{type:'application/json'}),'plotter.json');}),
    button('PNG保存',{class:'plain'},()=>task(message,async()=>{if(svg)await png(svg);}))
  );
  box.append(top,stage,viewKey,transport,infoBox,exports,message,summary);container.append(box);
  return {pause,message,get document(){return d;},set:async(result,payload,ok=()=>true)=>{
    if(!ok())return;
    pause();d=result.document;request=payload;motion=result.motion||null;t=Infinity;
    if((mode==='motion'||mode==='finished')&&!motion)await ensureMotion();
    if(!ok())return;
    draw();
    summary.replaceChildren();
    summary.append(el('div',{},`${d.glyphs.length} 字 · シード ${d.seed} · ${d.phase22.request.method} · SHA-256 ${d.model_sha256.slice(0,12)}…`));
    const detail=el('details');detail.append(el('summary',{},'学習状況・構成要素'));
    const states={seen:'学習済み',parts_seen:'未学習字・既知要素',parts_mixed:'未学習字・一部既知',parts_unseen:'未学習字・未知要素',
      phase13_kana:'仮名 / Phase 1.3',reference_punctuation:'記号 / 基準線'};
    for(const c of d.glyphs){
      const parts=(d.component_groups[c.character]||[]).map(x=>x.element+' '+x.position).join(' / ');
      const chip=el('span',{class:'chip '+(c.training_status.startsWith('parts_')?'test':''),title:parts},
        c.character+' '+(states[c.training_status]||c.training_status));detail.append(chip);
    }
    summary.append(detail);
  }};
}

function studio(isMotion=false){
  const layout=el('div',{class:'layout'}), controls=el('aside',{class:'card pad'});
  const content=el('div');
  layout.append(controls,content);workspace.append(layout);
  const board=player(content,isMotion?'motion':'pure');activePlayer=board;
  const text=el('textarea',{maxlength:220,'aria-label':'文章'});
  text.value=isMotion?'感謝。':info.letter;
  const preset=select(presets);preset.value='natural';
  const model=select(info.models), method=select({ '':'保存モデルの既定', ...Object.fromEntries(info.methods.map(m=>[m,m]))});
  const seed=el('input',{type:'number',min:0,max:4294967295,value:info.defaultSeed});
  const variant=el('input',{type:'number',min:0,max:1000,value:1});
  const cols=el('input',{type:'number',min:1,max:40,value:24});
  const sliders={};
  const advanced=el('details');advanced.append(el('summary',{},'揺らぎ・運筆の詳細'));
  const prominent=el('div');
  function slider(name){
    const wrap=el('label',{class:'field'}), row=el('span',{class:'slider-head'}), val=el('output');
    const k=el('input',{type:'range',min:0,max:info.controls[name],step:.01,'aria-label':controlNames[name]});
    k.oninput=()=>val.value=Number(k.value).toFixed(2);
    sliders[name]=[k,val];row.append(el('span',{},controlNames[name]),val);wrap.append(row,k);return wrap;
  }
  for(const name of ['variation','neatness'])prominent.append(slider(name));
  for(const name of Object.keys(controlNames).filter(k=>!sliders[k]))advanced.append(slider(name));
  function reset(){
    for(const [name,[input,display]] of Object.entries(sliders)){
      input.value=info.presets[preset.value][name];display.value=Number(input.value).toFixed(2);
      input.disabled=preset.value==='legacy'&&name!=='variation';
    }
  }
  preset.onchange=reset;reset();
  const viewNote=el('p',{class:'warn'});
  function methods(){
    const external=['tegomin','tekitou'].includes(model.value);
    method.disabled=external;if(external)method.value='';
    viewNote.textContent=external?'適応範囲は漢字です。仮名は共通のPhase 1.3を使用します。':'仮名はPhase 1.3の平均字形を使用します。';
  }
  model.onchange=methods;methods();
  const options=el('div',{class:'duo'});options.append(field('シード',seed),field('変種番号',variant));
  const run=button(isMotion?'運筆を計算':'生成する',{class:'action full'},()=>task(board.message,async ok=>{
    const req={text:text.value, model:model.value,method:method.value,preset:preset.value,seed:Number(seed.value),
      variant:Number(variant.value),columns:Number(cols.value),
      controls:Object.fromEntries(Object.entries(sliders).filter(([_,v])=>!v[0].disabled).map(([k,v])=>[k,Number(v[0].value)]))};
    const result=await api(isMotion?'/api/motion':'/api/generate',req);await board.set(result,req,ok);
  }));
  controls.append(el('h2',{},isMotion?'運筆の入力':'生成設定'),field('文章',text),field('学習元',model),field('学習方式',method),
    viewNote,field('プリセット',preset),prominent,options,field('一行の字数',cols),advanced,run);
  if(isMotion)controls.append(el('p',{},'上の「理想運筆 / A1 mini 制約」で切り替え。荷重・速度・Zはシミュレーション値です。'));
  run.click();
}

function smallDoc(doc, rows, size, origins){
  return {...doc,coordinate_system:{size},glyphs:rows.map((g,i)=>{
    const shift=origins[i].map((v,k)=>v-g.origin[k]);
    return {...g,origin:origins[i],strokes:g.strokes.map(s=>({...s,curve_parameters:{
      segments:s.curve_parameters.segments.map(seg=>seg.map(p=>p.map((v,k)=>v+shift[k])))}}))};
  })};
}
function repeat(){
  const box=el('section',{class:'card pad'}), form=el('div',{class:'bar'}), msg=el('div',{class:'status',role:'status'}), view=el('div');
  const input=el('input',{type:'text',value:'感','aria-label':'反復する文字'});
  const seed=el('input',{type:'number',value:info.defaultSeed,min:0});
  const strength=select({'0':'0','0.5':'0.5','1':'1','1.5':'1.5','2':'2','3':'3'});strength.value='2';
  const run=button('100字を生成',{class:'action'},()=>task(msg,async ok=>{
    if([...input.value.trim()].length!==1)throw Error('文字を1字入力してください');
    const c=input.value.trim(),wanted=Number(strength.value);
    const base={text:c.repeat(100),preset:'natural',columns:10,seed:Number(seed.value)};
    const [a,b]=await Promise.all([api('/api/generate',{...base,controls:{variation:0}}),
      api('/api/generate',{...base,controls:{variation:wanted}})]);
    if(!ok())return;
    const rows=b.document.glyphs;
    const band=el('div',{class:'bands'});
    for(const [label,doc] of [['強度0 · 同一座標の複製',a.document],[`強度${wanted} · 先頭10字`,b.document]]){
      band.append(panel(label,centerSvg(smallDoc(doc,doc.glyphs.slice(0,10),[1110,109],
        doc.glyphs.slice(0,10).map((_,i)=>[i*110,0])))));
    }
    const overlay=svgBase({coordinate_system:{size:[109,109]},source:b.document.source});
    for(const {c} of each(smallDoc(b.document,rows,[109,109],rows.map(()=>[0,0])))){
      overlay.append(purePath(c,{opacity:.045,stroke:'#086d64','stroke-width':1}));
    }
    band.append(panel('100字の重ね合わせ · 低不透明度',overlay));
    const list=panel(`全100字 · 強度${wanted}`,centerSvg(b.document));list.classList.add('repeated');
    const save=button('100字のJSON保存',{class:'plain'},()=>download(
      new Blob([JSON.stringify(b.document)],{type:'application/json'}),'repetition.json'));
    view.replaceChildren(band,list,save);list.style.margin='12px 0';
    const changed=rows.filter((after,j)=>{
      const before=a.document.glyphs[j];
      return after.strokes.some((stroke,k)=>stroke.curve_parameters.segments.some((seg,l)=>
        seg.some((p,m)=>p.some((x,n)=>Math.abs((x-after.origin[n])-
          (before.strokes[k].curve_parameters.segments[l][m][n]-before.origin[n]))>1e-6))));
    }).length;
    status(msg,`100字のうち ${changed} 字の字形が変化しました。字の移動は集計から除外。`);
  }));
  form.append(field('文字',input),field('シード',seed),field('強度',strength),run);
  box.append(el('h2',{},'反復筆記'),el('p',{},'同じ座標を複製する強度0と、同じシードで揺らぎを加えた100字。'),
    form,msg,view);workspace.append(box);run.click();
}

function few(){
  const box=el('section',{class:'card pad'}), bar=el('div',{class:'bar'}), msg=el('div',{class:'status',role:'status'});
  const list=el('div',{class:'meta'}), output=el('div',{class:'panel-grid'});
  const character=el('input',{type:'text',value:'感',list:'heldout','aria-label':'取り置きの漢字'});
  const available=el('datalist',{id:'heldout'});
  let frozen=null;
  const run=button('取り置き字を生成',{class:'action'},()=>task(msg,async ok=>{
    const c=character.value.trim();
    if(!frozen?.heldout.includes(c)||frozen.training.includes(c))throw Error('教師50字に含まれない指定の取り置き字を入力してください');
    const result=await api('/api/generate',{text:c,model:'few',variant:0});
    const reference=await api('/api/reference?char='+encodeURIComponent(c));
    if(!ok())return;
    const glyph=result.document.glyphs[0];
    output.replaceChildren(panel('KanjiVG 基準',centerSvg(reference.reference)),
      panel('教師50字からの生成 · '+glyph.training_status,centerSvg(smallDoc(result.document,[glyph],[109,109],[[0,0]]))),
      panel('評価専用 · Klee One推定軌跡',centerSvg(reference.evaluation)));
    status(msg,`推定参考の信頼度 ${reference.confidence.toFixed(2)}。評価参考は生成後に取得しました。`);
  }));
  bar.append(field('取り置きの漢字',character),run);
  box.append(el('h2',{},'未学習文字'),el('p',{},'教師50字と独立した評価字。推定参考は実測筆跡ではありません。'),
    list,available,bar,msg,output);workspace.append(box);
  task(msg,async ok=>{
    frozen=await api('/api/few');if(!ok())return;
    list.textContent='教師50字　'+frozen.training.join(' ');
    for(const c of frozen.heldout)available.append(el('option',{value:c}));
    status(msg,'');setTimeout(()=>{if(ok())run.click();},0);
  });
}

function transfer(){
  const box=el('section',{class:'card pad'}), bar=el('div',{class:'bar'}), msg=el('div',{class:'status',role:'status'}), output=el('div',{class:'panel-grid'});
  const t=el('textarea',{maxlength:120});t.value='お力添えに感謝申し上げます。';
  const run=button('同文を比較',{class:'action'},()=>task(msg,async ok=>{
    const data=await Promise.all(['tegomin','tekitou'].flatMap(model=>[0,1].map(variant=>api('/api/generate',{
      model, text:t.value,variant,columns:18,preset:'faithful',seed:info.defaultSeed}))));
    if(!ok())return;
    output.replaceChildren(...data.map((v,i)=>panel(info.models[i<2?'tegomin':'tekitou']+' · '+(i%2?'変種':'平均字形'),centerSvg(v.document))));
  }));
  const input=field('比較する文章',t);input.classList.add('text');bar.append(input,run);
  box.append(el('h2',{},'筆跡転移'),el('p',{},'各書体50字で適応。仮名の平均字形は共通、漢字だけが筆跡適応の対象です。'),
    bar,msg,output);workspace.append(box);run.click();
}

function hierarchy(){
  const box=el('section',{class:'card pad'}), bar=el('div',{class:'bar'}), msg=el('div',{class:'status',role:'status'}), output=el('div');
  const c=el('input',{type:'text',value:'森','aria-label':'構造を表示する漢字'});
  const run=button('変形を表示',{class:'action'},()=>task(msg,async ok=>{
    const data=await api('/api/hierarchy',{text:c.value.trim()});
    if(!ok())return;
    const strip=el('div',{class:'bands'}), pane=el('div',{class:'panel-grid'}), slider=el('input',{type:'range',min:0,max:4,value:4,'aria-label':'変形の段階'});
    for(const x of data.stages)strip.append(panel(x.label,centerSvg(x.document)));
    const set=()=>{const x=data.stages[Number(slider.value)];pane.replaceChildren(panel(x.label+' · 制御点',centerSvg(x.document,true)));};
    slider.oninput=set;set();output.replaceChildren(strip,field('段階',slider),pane);
  }));
  bar.append(field('常用漢字1字',c),run);
  box.append(el('h2',{},'階層の変形'),el('p',{},'基準線に大域変位、構成要素の変位、筆画の端点変位、局所曲線を順に適用。'),
    bar,msg,output);workspace.append(box);run.click();
}
function research(){
  const box=el('section',{class:'card pad'}), figure=el('figure');
  figure.append(el('img',{src:'/figures/research.png',alt:'教師数、方式、揺らぎ、構成要素、適応、構造検査の6図'}));
  box.append(el('h2',{},'実験結果'),el('p',{},'これまでの独立評価と揺らぎ試験から再構成。人による自然さ評価は未実施です。'),
    el('a',{href:'/figures/research.svg'},'図をSVGで開く'),el('p',{},''),
    el('a',{href:'/figures/figure-data.json'},'集計データと出典のハッシュ'),figure,
    el('a',{href:'/figures/render-audit.json'},'描画監査の数値'));workspace.append(box);
}
function comparisonDocument(dataset, run, text, method) {
  const advance = 115, margin = 12, columns = 18;
  let row = 0, col = 0, maxColumns = 0;
  const glyphs = [], penEvents = [];
  for (const character of text) {
    if (character === '\n') { row++; col = 0; continue; }
    if (col === columns) { row++; col = 0; }
    const origin = [margin + advance*col++, margin + advance*row];
    maxColumns = Math.max(maxColumns, col);
    if (character === ' ' || character === '　') continue;
    const entry = run.glyphs[character] || dataset.punctuation[character];
    if (!entry) throw Error('比較データにない文字です · ' + character);
    const curves = entry.curves[method] || entry.curves.reference;
    const glyphIndex = glyphs.length;
    const strokes = curves.map((stroke, i) => {
      const segments = stroke.map(segment => segment.map(p=>p.map((x,k)=>x+origin[k])));
      const id = method+'-'+glyphIndex+'-'+(i+1);
      const first = segments[0][0], last = segments.at(-1)[3];
      penEvents.push(
        {glyph_index:glyphIndex,stroke_id:id,action:'move',pen_state:'up',position:first},
        {glyph_index:glyphIndex,stroke_id:id,action:'lower',pen_state:'down',position:first},
        {glyph_index:glyphIndex,stroke_id:id,action:'trace_curve',pen_state:'down'},
        {glyph_index:glyphIndex,stroke_id:id,action:'lift',pen_state:'up',position:last}
      );
      return {stroke_id:id,stroke_order:i+1,start:first,end:last,curve_parameters:{segments}};
    });
    glyphs.push({character,glyph_index:glyphIndex,origin,strokes,training_status:entry.status});
  }
  return {
    text, method, kind:'mixed-script-stroke-document', schema_version:1, glyphs,
    pen_events:penEvents, source:dataset.reference,
    coordinate_system:{size:[maxColumns*advance+2*margin,(row+1)*advance+2*margin],cell:109},
    model_sha256:method==='sdt'?run.sdt_checkpoint_sha256:run.plotter_checkpoint_sha256,
    phase23:{writer:run.writer,budget:run.budget,support:run.support,seed:dataset.seed}
  };
}

function replayPaths(svg, active) {
  const tracks = [...svg.querySelectorAll('[data-track=center]')];
  const lengths = tracks.map(p => p.getTotalLength());
  const total = lengths.reduce((a,b)=>a+b,0);
  if (!total) return;
  const start = performance.now(), ms = Math.max(1100, total*2);
  function advance(now) {
    if (!active()) return;
    let left = (now-start)/ms*total;
    for (const [i,p] of tracks.entries()) {
      const length = lengths[i];
      p.setAttribute('visibility', left>0?'visible':'hidden');
      if (left<length && left>0) p.setAttribute('stroke-dasharray',left+' '+(length+1));
      else p.removeAttribute('stroke-dasharray');
      left -= length;
    }
    if (now-start<ms) requestAnimationFrame(advance);
  }
  requestAnimationFrame(advance);
}

async function artifactJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error('比較データを読み込めません。Phase 2.3の実験を先に実行してください。');
  return response.json();
}

let phase23Data;
function modelComparison() {
  const display = el('section',{class:'card pad'});
  const controls = el('div',{class:'bar'});
  const infoLine = el('p');
  const support = el('details');
  const pane = el('div',{class:'panel-grid'});
  const repeat = el('div',{class:'panel-grid'});
  const message = el('div',{class:'status',role:'status'});
  const writer = select({klee:'Klee One',tegomin:'New Tegomin',tekitou:'適当ポエム'});
  const budget = select({12:'12',50:'50',100:'100'});budget.value='50';
  const text = el('textarea',{maxlength:60,'aria-label':'比較する文章'});
  const metrics = el('div');
  let paint = 0;
  function render() {
    const serial = ++paint;
    const data = phase23Data, selected = writer.value, count = Number(budget.value);
    const run = data.runs[`${selected}-${count}`];
    const input = text.value.trim();
    if (!input) throw Error('比較する文字を入力してください');
    const docs = Object.keys(data.methods).map(method => [method,comparisonDocument(data,run,input,method)]);
    infoLine.textContent = run.writer + ' · 共通の見本' + count + '字 ／ ' +
      (run.cohort==='same_source'?'同じ書体で学習':'別書体で事前学習したPlotterモデルを適応');
    support.replaceChildren(el('summary',{},'使用した見本文字'),el('div',{},run.support.join(' ')));
    const flags = docs[0][1].glyphs.map(g=>g.character+' '+({seen:'見本にあり',unseen:'見本にない',demo_only:'表示用',shared_punctuation:'共通記号'}[g.training_status]||g.training_status));
    support.append(el('p',{},[...new Set(flags)].join(' ／ ')));
    pane.replaceChildren();
    for (const [method, doc] of docs) {
      const svg = centerSvg(doc);
      const card = panel(data.methods[method],svg);
      const bar = el('div',{class:'exports'});
      bar.append(
        button('筆順を再生',{class:'plain'},()=>replayPaths(svg,()=>display.isConnected && serial===paint)),
        button('SVG',{class:'plain'},()=>download(new Blob([serialize(centerSvg(doc))],{type:'image/svg+xml'}),method+'.svg')),
        button('JSON',{class:'plain'},()=>download(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}),method+'.json')),
        button('PNG',{class:'plain'},()=>task(message,()=>png(centerSvg(doc))))
      );
      card.append(bar);pane.append(card);
    }
    const chosen = docs.find(([method])=>method==='hierarchical')[1], sdt = docs.find(([method])=>method==='sdt')[1];
    const overlap = svgBase(chosen);
    const add = (doc,color)=>{for (const {c} of each(doc)) overlap.append(purePath(c,{stroke:color,opacity:.55}));};
    add(chosen,'#167f80');add(sdt,'#b05734');
    pane.append(panel('階層RBF（青緑）・SDT（橙）の重ね合わせ',overlap));
    const report = data.summary.filter(r=>r.writer===selected && r.budget===count && r.split==='unseen');
    const table = el('table',{class:'motion-summary','aria-label':'モデル別の比較指標'});
    const addRow = (labels, heading=false)=>{
      const row=el('tr');
      for (const label of labels) row.append(el(heading?'th':'td',{},label));
      table.append(row);
    };
    addRow(['方式','字数','字形Chamfer','対応筆画Fréchet','画数一致','ms/字'],true);
    const format=(x,n)=>x==null?'—':x.toFixed(n);
    for (const r of report) addRow([data.methods[r.method],r.n,format(r.glyph_chamfer,2),
      format(r.matched_frechet,2),format(100*r.stroke_count_match,0)+'%',format(r.generation_seconds_per_glyph*1000,1)]);
    metrics.replaceChildren(el('h3',{},'独立した比較字の計測'),table);
  }
  const show = button('同文を比較',{class:'action'},()=>task(message,()=>render()));
  const showRepeat = button('反復筆記を表示',{class:'plain'},()=>task(message,async ok=>{
    const data = await artifactJson('/phase23/repetition.json');
    if (ok()) repeat.replaceChildren(...data.documents.map(r=>panel(r.label,centerSvg(r.document))));
  }));
  controls.append(field('学習元',writer),field('見本文字数',budget),field('比較する文章',text),show,showRepeat);
  display.append(el('h2',{},'モデル比較'),
    el('p',{},'同じ見本で得た筆画を表示します。SDTの事前学習に含まれた文字・筆記者は未確認です。参考軌跡はフォントからの推定です。'),
    controls,infoLine,support,message,pane,metrics,repeat);
  workspace.append(display);
  task(message,async ok=>{
    phase23Data ||= await artifactJson('/phase23/comparison.json');
    if (!ok()) return;
    text.value = phase23Data.letter;
    const edit = ()=>{try { render(); status(message,''); } catch (e) {status(message,e.message,true);}};
    writer.onchange = edit; budget.onchange = edit;
    render();
  });
}

function imageStyle() {
  const root = el('section',{class:'card pad'}), head = el('div',{class:'bar'});
  const msg = el('div',{class:'status',role:'status'}), content = el('div',{class:'image-style-grid'});
  const sourcePane = el('div'), outputPane = el('div'), regionPane = el('div'), profileSummary = el('p');
  const input = el('input',{type:'file',accept:'image/png,image/jpeg,image/webp','aria-label':'手書き画像'});
  const correction = el('input',{type:'text','aria-label':'正しい文章（任意）'});
  const preset = select({'':'選ぶ'});
  preset.setAttribute('aria-label','学習済みプロフィール');
  const text = el('textarea',{maxlength:160,'aria-label':'生成する文章'});
  text.value = 'お手紙をありがとうございます。';
  const method = select({geometry:'画像・形状特徴',stroke_rbf:'筆画RBF',hierarchical:'階層RBF',gnn:'階層GNN',sdt_writer:'画像・SDT筆記者特徴'});
  const profileFile = el('input',{type:'file',accept:'application/json,.json','aria-label':'プロフィール読込'});
  const options = el('div',{class:'bar'});
  let analysis = null, working = '', profile = null, original = '', rows = [], output = null;
  let selected = 0, edits = {};

  const range = (label,max,value) => {
    const node=el('input',{type:'range',min:0,max,step:.05,value,'aria-label':label});
    const amount=el('output',{},value.toFixed(2));node.oninput=()=>amount.textContent=Number(node.value).toFixed(2);
    const wrap=field(label,node);wrap.append(amount);options.append(wrap);return node;
  };
  const strength=range('スタイル',1.7,1), shape=range('字形',1,1), placement=range('配置',1,.65);
  const variation=range('揺らぎ',3,.25), neatness=range('構造補正',1,1);

  async function readFile(file) {
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(file);
    });
  }
  function bytes(url) {return url.split(',')[1];}

  preset.onchange=()=>task(msg,async ok=>{
    if(!preset.value)return;
    const p=await api('/phase24/preset/'+preset.value);
    if(!ok())return;
    original='/phase24/source/'+preset.value;working='';edits={};selected=0;
    profile=p.profile;analysis=p.analysis;rows=p.rows;
    redrawSource();showProfile();
  });
  input.onchange=()=>task(msg,async ok=>{
    if(!input.files.length)return;
    const url=await readFile(input.files[0]);if(!ok())return;
    original=url;working='';analysis=null;rows=[];edits={};profile=null;selected=0;
    redrawSource();showProfile();
  });
  const recognize=button('OCRを実行',{class:'action'},()=>task(msg,async ok=>{
    if(!input.files.length)throw Error('手書き画像を選んでください');
    const file=input.files[0], url=await readFile(file);
    const data=await api('/api/phase24/recognize',{name:file.name,image:bytes(url),transcript:correction.value});
    if(!ok())return;
    original=url;working=data.working_png;analysis=data.analysis;profile=null;rows=[];edits={};selected=0;
    redrawSource();showProfile();
  }));
  const learn=button('推定・学習する',{class:'action'},()=>task(msg,async ok=>{
    if(!working||!analysis)throw Error('画像を選び、OCRを実行してください');
    const learned=await api('/api/phase24/learn',{analysis,working_png:working,edits});
    if(!ok())return;
    rows=learned.rows;profile=learned.profile;
    redrawSource();showProfile();
  }));
  const saveProfile=button('プロフィール保存',{class:'plain'},()=>{
    if(profile)download(new Blob([JSON.stringify(profile,null,2)],{type:'application/json'}),'writer-profile.json');
  });
  const saveScan=button('学習記録を保存',{class:'plain'},()=>{
    if(!original||!analysis)return;
    const record={original,analysis,working_png:working,edits,estimated_strokes:rows,profile};
    download(new Blob([JSON.stringify(record)],{type:'application/json'}),'writer-learning-record.json');
  });
  profileFile.onchange=()=>task(msg,async ok=>{
    if(!profileFile.files.length)return;
    const p=JSON.parse(await profileFile.files[0].text());
    if(p.kind!=='plotter_image_writer_profile'||p.schema_version!==1)throw Error('筆跡プロフィールの形式が違います');
    if(ok()){profile=p;showProfile();}
  });
  const generate=button('文章を生成',{class:'action'},()=>task(msg,async ok=>{
    if(!profile && Number(strength.value)!==0)throw Error('プロフィールを選ぶか、画像から学習してください');
    const result=await api('/api/phase24/generate',{text:text.value,profile,method:method.value,
      style:Number(strength.value),shape:Number(shape.value),placement:Number(placement.value),
      variation:Number(variation.value),neatness:Number(neatness.value)});
    if(!ok())return;
    output=result.document;
    const svg=centerSvg(output);
    const known=output.glyphs.filter(g=>g.training_status==='seen_image');
    const unseen=output.glyphs.filter(g=>g.training_status==='unseen_image');
    const footer=el('div',{class:'exports'});
    footer.append(
      button('SVG',{class:'plain'},()=>download(new Blob([serialize(svg)],{type:'image/svg+xml'}),'image-style.svg')),
      button('JSON',{class:'plain'},()=>download(new Blob([JSON.stringify(output,null,2)],{type:'application/json'}),'image-style.json')),
      button('PNG',{class:'plain'},()=>task(msg,()=>png(svg)))
    );
    const box=panel('生成結果',svg);
    box.append(el('p',{},'学習済み '+[...new Set(known.map(g=>g.character))].join('')+' ／ 未学習 '+[...new Set(unseen.map(g=>g.character))].join('')),footer);
    outputPane.replaceChildren(box);
  }));
  outputPane.append(el('p',{},'生成するとここに表示されます。'));
  function showProfile() {
    saveProfile.disabled=!profile;
    saveScan.disabled=!analysis;
    if(!profile){profileSummary.textContent='';return;}
    const l=profile.layout, w=profile.writer;
    profileSummary.textContent=(w.writer_id||w.name)+' · 学習済み '+profile.trained_characters.join('')+
      ' ／ 字間と漢字高の比 '+Number(l.ink_gap_over_kanji_height).toFixed(2)+
      ' ／ 書き進みの傾き '+Number(l.ink_baseline_slope).toFixed(3);
    method.querySelector('option[value=sdt_writer]').disabled=!profile.sdt_writer?.embedding?.used;
    if(method.value==='sdt_writer'&&!profile.sdt_writer?.embedding?.used)method.value='geometry';
  }
  function redrawSource() {
    sourcePane.replaceChildren();regionPane.replaceChildren();
    if(!original)return;
    const framed=el('div',{class:'scan-overlay'});
    framed.append(el('img',{src:original,alt:'原画像'}));
    const box=panel('学習元の原画像',framed);sourcePane.append(box);
    if(!analysis)return;
    const [w,h]=analysis.preprocessing.original_size;
    const overlay=sv('svg',{viewBox:'0 0 '+w+' '+h,'aria-label':'原画像上の文字領域'});
    const entries=rows.length?rows:analysis.regions;
    entries.forEach((r,i)=>{
      const edit=edits[i], box=edit?.box;
      let polygonPoints=r.original_polygon;
      if(box){
        const [[a,b,tx],[c,d,ty]]=analysis.preprocessing.working_from_original;
        const [x0,y0,x1,y1]=box;
        polygonPoints=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]].map(([x,y])=>[
          (d*(x-tx)-b*(y-ty))/(a*d-b*c),(-c*(x-tx)+a*(y-ty))/(a*d-b*c)
        ]);
      }
      const points=polygonPoints.map(p=>p.join(',')).join(' ');
      const polygon=sv('polygon',{points,fill:i===selected?'#1c9e7030':'transparent',
        stroke:i===selected?'#087766':'#4c766b','stroke-width':w/420});
      polygon.onclick=()=>{selected=i;redrawSource();};
      overlay.append(polygon);
    });
    framed.append(overlay);
    box.append(el('p',{},'OCR '+analysis.raw_text+' ／ '+(analysis.orientation==='vertical'?'縦書き':'横書き')));
    if(!entries.length)return;
    const row=entries[selected], edit=edits[selected]||{};
    const regions=select(Object.fromEntries(entries.map((r,i)=>[i,(i+1)+' '+(edits[i]?.character||r.character)])));
    regions.value=String(selected);regions.onchange=()=>{selected=Number(regions.value);redrawSource();};
    const entry=el('input',{type:'text',maxlength:1,value:edit.character||row.character,'aria-label':'認識した文字'});
    const coords=el('input',{type:'text',value:(edit.box||row.box).join(','),'aria-label':'補正画像上の文字領域'});
    const exclude=el('input',{type:'checkbox','aria-label':'学習から除外'});
    exclude.checked=Boolean(edit.excluded);
    const save=button('修正を反映',{class:'plain'},()=>task(msg,async()=>{
      const box=coords.value.split(',').map(Number);
      if(box.length!==4||box.some(v=>!Number.isInteger(v)))throw Error('領域は整数の x0,y0,x1,y1 で指定してください');
      edits[selected]={character:entry.value,box,excluded:exclude.checked,approved:true};
      redrawSource();status(msg,'修正を記録しました。学習時に反映されます。');
    }));
    const toolbar=el('div',{class:'bar'});toolbar.append(field('領域',regions),field('文字',entry),
      field('補正画像上の領域',coords),field('除外',exclude),save);
    regionPane.append(toolbar);
    if(row.curves) {
      const svg=svgBase({coordinate_system:{size:[109,109]},source:analysis.source});
      for(const p of row.reference)svg.append(purePath(p,{stroke:'#147770',opacity:.60,'stroke-width':1.8}));
      for(const p of row.curves)svg.append(purePath(p,{'stroke-width':2.2}));
      const panelBox=panel('基準（緑）と推定筆画（黒）',svg);
      panelBox.append(el('p',{},'信頼度 '+row.confidence.toFixed(2)+' ／ 実画像の縦横比 '+row.features.observed_ink_aspect.toFixed(2)+
             ' ／ 推定 '+row.features.estimated_stroke_count+'画'));
      regionPane.append(panelBox);
    } else {
      regionPane.append(el('p',{},'領域の信頼度 '+Number(row.segmentation_confidence).toFixed(2)));
    }
  }

  head.append(field('手書き画像',input),field('正しい文章（任意）',correction),recognize,learn);
  const profileBar=el('div',{class:'bar'});profileBar.append(field('学習済みプロフィール',preset),saveProfile,saveScan,field('読み込み',profileFile));
  const config=el('div',{class:'image-style-config'});
  config.append(field('生成する文章',text),field('方法',method),options,generate);
  content.append(sourcePane,outputPane);
  root.append(el('h2',{},'画像から学習'),el('p',{},'原画像と文字領域を確認し、筆跡を学習して別の文章に使えます。'),
    head,profileBar,profileSummary,msg,content,regionPane,config);
  workspace.append(root);
  showProfile();
  api('/phase24/presets').then(data=>{
    if(!root.isConnected)return;
    for(const id of data.presets)preset.append(el('option',{value:id},id));
    text.value=data.text;
  }).catch(()=>{});
}

function compositionStudio(){
  const root=el('section',{class:'research-section composition'});
  const message=el('p',{class:'status',role:'status'});
  const text=el('textarea',{rows:3,maxlength:220,'aria-label':'合成する文章'});
  text.value='先日はお時間をいただき、ありがとうございました。\nまたお会いできる日を楽しみにしています。';
  const direction=select({horizontal:'横書き',vertical:'縦書き（横書き資料から推定）'});
  const preset=select({});
  const seed=el('input',{type:'number',min:0,max:2147483647,value:22526});
  const overlay=el('input',{type:'checkbox'});
  const stage=el('div',{class:'composition-results'});
  const left=el('div',{class:'stage composition-paper',id:'composition-classic'});
  const right=el('div',{class:'stage composition-paper',id:'composition-new'});
  stage.append(panel('基準',left),panel('合成した文章',right));
  const controls=el('div',{class:'composition-settings'});
  const sourceBar=el('div',{class:'composition-sources'});
  const feature=el('fieldset',{class:'composition-weights'});
  feature.append(el('legend',{},'特徴群ごとの混合比率'));
  const saves=el('div',{class:'exports'});
  const inputs={};
  function slider(key,label,min,max,value,target){
    const r=el('input',{type:'range',min,max,step:.05,value});
    const shown=el('output',{},value);
    const wrap=el('div',{class:'composition-slider'});
    wrap.append(r,shown);
    r.addEventListener('input',()=>{shown.value=Number(r.value).toFixed(2);schedule();});
    target.append(field(label,wrap));
    inputs[key]={input:r,shown};
  }
  controls.append(field('セット',preset),field('書字方向',direction),field('シード',seed));
  slider('strength','適用強度',0,1.7,1,controls);
  slider('placement','配置強度',0,1,1,controls);
  slider('variation','揺らぎ',0,3,.35,controls);
  slider('neatness','構造補正',0,1,1,controls);
  controls.append(field('字間と内部余白を表示',overlay));
  const names={whole:'全体形状',stroke:'筆画形状',component:'構成要素',space:'内部余白',
    script:'字種バランス',layout:'字間・行の配置',marks:'濁点・半濁点',rhythm:'連続する文字の揺らぎ'};
  const weights={};
  let library,doc,classic,zoomTimer,sequence=0,classicCache;
  function recipe(){
    return Object.fromEntries(Object.entries(weights).map(([key,all])=>[key,Object.fromEntries(
      Object.entries(all).filter(([,c])=>Number(c.input.value)>0).map(([w,c])=>[w,Number(c.input.value)]))]));
  }
  function settings(){
    const values=Object.fromEntries(Object.entries(inputs).map(([k,v])=>[k,Number(v.input.value)]));
    return {...values,direction:direction.value,seed:Number(seed.value),recipe:recipe(),
      text:text.value,columns:direction.value==='vertical'?16:24};
  }
  function setRecipe(value){
    for(const [g,m] of Object.entries(weights)){
      for(const [w,item] of Object.entries(m)){
        item.input.value=value[g]?.[w]||0;
        item.shown.value=Number(item.input.value).toFixed(2);
      }
    }
  }
  function visualization(d){
    const layer=centerSvg(d);
    if(!overlay.checked || !d.phase25)return layer;
    for(const g of d.glyphs){
      const [lo,hi]=g.phase25_bounds;
      const marker=sv('rect',{x:lo[0],y:lo[1],width:hi[0]-lo[0],height:hi[1]-lo[1],fill:'none',
        stroke:'#08766c','stroke-width':.7,'stroke-dasharray':'3 3','data-guide':'glyph-bounds'});
      layer.append(marker);
      for(const r of g.phase25_internal_gaps||[]){
        const [u,v]=[r.from,r.to];
        const connector=sv('line',{x1:u[0],y1:u[1],x2:v[0],y2:v[1],stroke:'#2d6292',
          opacity:.65,'stroke-width':.75,'stroke-dasharray':'2 3','data-guide':'internal-spacing'});
        const tip=sv('title');tip.textContent='筆画間の距離 '+r.distance.toFixed(1);
        connector.append(tip);layer.append(connector);
      }
    }
    for(const r of d.phase25.spacing){
      const [start,end]=r.guide;
      const arrow=sv('line',{x1:start[0],y1:start[1],x2:end[0],y2:end[1],stroke:'#9d4d18',
        'stroke-width':1.25,'data-guide':'optical-gap'});
      const t=sv('title');t.textContent='光学的な字間 '+r.optical_gap.toFixed(1);arrow.append(t);layer.append(arrow);
    }
    return layer;
  }
  function draw(){
    if(!classic || !doc)return;
    const [w,h]=classic.coordinate_system.size.map((v,i)=>Math.max(v,doc.coordinate_system.size[i]));
    for(const [board,svg] of [[left,centerSvg(classic)],[right,visualization(doc)]]){
      svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
      svg.setAttribute('width',w);svg.setAttribute('height',h);
      svg.querySelector('rect').setAttribute('width',w);svg.querySelector('rect').setAttribute('height',h);
      board.replaceChildren(svg);
    }
  }
  async function generate(ticket){
    if(!root.isConnected)return;
    const request=settings();
    const baseline={...request,recipe:{},strength:0};
    const key=JSON.stringify(baseline);
    try{
      status(message,'ストロークを計算しています…');
      const [inD,outD]=await Promise.all([
        key===classicCache?.key?classicCache.value:api('/api/phase25/compose',baseline),
        api('/api/phase25/compose',request)
      ]);
      if(!root.isConnected || ticket!==sequence)return;
      classicCache={key,value:inD};
      doc=outD.document;classic=inD.document;draw();
      const pooled=doc.glyphs.some(g=>Object.values(g.phase25_mark?.support||{}).some(s=>s.source==='cross_writer'));
      status(message,`${doc.glyphs.length}字 · ${each(doc).length}筆画${doc.phase25?.profile_license?' · 非商用研究用':''}${pooled?' · 一部の濁点・半濁点は複数筆記者から推定':''}`);
    }catch(error){if(ticket===sequence && root.isConnected)status(message,error.message,true);}
  }
  function schedule(){
    if(!library)return;
    clearTimeout(zoomTimer);
    const ticket=++sequence;
    zoomTimer=setTimeout(()=>generate(ticket),260);
  }
  text.addEventListener('input',schedule);
  seed.addEventListener('input',schedule);
  direction.addEventListener('change',schedule);
  overlay.addEventListener('change',draw);
  preset.addEventListener('change',()=>{
    if(library.presets[preset.value])setRecipe(library.presets[preset.value]);
    schedule();
  });
  const open=el('input',{type:'file',accept:'application/json,.json','aria-label':'プリセットを読み込む'});
  let rowOrdinal=0;
  open.addEventListener('change',async ()=>{
    try{
      const f=open.files[0];if(!f)return;
      const saved=JSON.parse(await f.text());
      if(saved.kind!=='plotter_25_recipe' || typeof saved.recipe!=='object' || !saved.recipe)
        throw Error('筆跡合成で保存したプリセットを選んでください。');
      for(const [k,v] of Object.entries(saved.recipe)){
        if(!weights[k] || typeof v!=='object' || !v || Object.entries(v).some(
          ([w,amount])=>!weights[k][w] || typeof amount!=='number' || amount<0 || amount>1))
          throw Error('プリセットに使用できない筆記者または比率が含まれます。');
      }
      for(const [k,r] of Object.entries(inputs)){
        if(typeof saved[k]==='number'){
          r.input.value=saved[k];r.shown.value=Number(r.input.value).toFixed(2);
        }
      }
      if(['horizontal','vertical'].includes(saved.direction))direction.value=saved.direction;
      if(Number.isSafeInteger(saved.seed) && saved.seed>=0)seed.value=saved.seed;
      setRecipe(saved.recipe);preset.value='custom';schedule();
    }catch(err){status(message,err.message,true);}
    finally{open.value='';}
  });
  const saveConfig=button('プリセットを保存',{},()=>{
    const {text,columns,...keep}=settings();
    const ids=new Set(Object.values(keep.recipe).flatMap(group=>Object.keys(group)));
    const provenance=Object.fromEntries([...ids].map(w=>[w,library.writers[w]]));
    download(new Blob([JSON.stringify({kind:'plotter_25_recipe',...keep,provenance},null,2)],{type:'application/json'}),
      'plotter-composition-preset.json');
  });
  saves.append(button('SVG',{},()=>doc&&download(new Blob([serialize(centerSvg(doc))],
    {type:'image/svg+xml'}),'plotter-composition.svg')),
    button('JSON',{},()=>doc&&download(new Blob([JSON.stringify(doc,null,2)],
      {type:'application/json'}),'plotter-composition.json')),button('PNG',{},()=>doc&&png(centerSvg(doc))),
    saveConfig,field('プリセットを読み込む',open));
  const details=el('details');
  details.append(el('summary',{},'筆記者と特徴ごとの比率'),feature,sourceBar);
  root.append(el('h2',{},'筆跡合成スタジオ'),field('文章',text),controls,message,stage,saves,details);
  workspace.append(root);
  api('/phase25/library').then(result=>{
    if(!root.isConnected)return;
    library=result;
    const titles={classic:'基準',layout:'配置のみ',shape:'筆跡合成のみ',combined:'配置と筆跡合成',
      'blend-25':'筆画 A 25%','blend-75':'筆画 A 75%',custom:'カスタム'};
    for(const id of [...Object.keys(result.presets),'custom'])
      preset.append(el('option',{value:id},titles[id]||id));
    const writers=Object.keys(result.writers);
    for(const w of writers){
      const card=el('figure');
      card.append(el('img',{src:'/phase25/source/'+w,alt:'原画像 '+w,loading:'lazy'}),
        el('figcaption',{},w+' · CC BY-NC 4.0'));
      sourceBar.append(card);
    }
    for(const [k,title] of Object.entries(names)){
      weights[k]={};
      const row=el('div',{class:'composition-weight-row'});
      row.append(el('strong',{},title));
      for(const w of writers){
        const bar=el('input',{type:'range',min:0,max:1,step:.05,value:0,id:'blend-'+rowOrdinal++});
        const out=el('output',{},'0.00');
        const slot=el('div');slot.append(bar,out);
        bar.setAttribute('aria-label',title+' '+w);
        bar.addEventListener('input',()=>{out.value=Number(bar.value).toFixed(2);preset.value='custom';schedule();});
        weights[k][w]={input:bar,shown:out};
        row.append(field(w,slot));
      }
      feature.append(row);
    }
    preset.value='combined';setRecipe(result.presets.combined);schedule();
  }).catch(e=>status(message,e.message,true));
}

const routes={studio:()=>studio(),motion:()=>studio(true),repeat,few,transfer,hierarchy,research,comparison:modelComparison,'image-style':imageStyle,composition:compositionStudio,exhibit:()=>exhibition(),'stroke-study':()=>handwritingStudy(),'kanji-parts':()=>kanjiPartStudy(),'component-style':()=>kanjiPartStudy('phase29'),'writer-analysis':()=>writerAnalysis(),'stroke-audit':()=>strokeAudit(),'recognition-audit':()=>recognitionAudit(),'native-audit':()=>nativeAudit()};
function route(name){
  epoch++;activePlayer?.pause();activePlayer=null;workspace.replaceChildren();
  for(const b of document.querySelectorAll('[data-tab]')){
    const active=b.dataset.tab===name;b.classList.toggle('selected',active);b.setAttribute('aria-current',active?'page':'false');
  }
  const version=document.querySelector(".intro .phase");
  if(version)version.textContent=({'native-audit':'Phase 3.3','recognition-audit':'Phase 3.2','stroke-audit':'Phase 3.1','writer-analysis':'Phase 3.0','component-style':'Phase 2.9','kanji-parts':'Phase 2.8','stroke-study':'Phase 2.7',exhibit:'Phase 2.6'})[name]||'Phase 2.2';
  routes[name]();
}
api('/api/info').then(data=>{
  info=data;workspace.setAttribute('aria-busy','false');
  if(data.nativeAudit)document.querySelector('[data-tab="native-audit"]').hidden=false;
  if(data.recognitionAudit)document.querySelector('[data-tab="recognition-audit"]').hidden=false;
  if(data.strokeAudit)document.querySelector('[data-tab="stroke-audit"]').hidden=false;
  if(data.writerAnalysis)document.querySelector('[data-tab="writer-analysis"]').hidden=false;
  if(data.componentStyle)document.querySelector('[data-tab="component-style"]').hidden=false;
  if(data.kanjiHierarchy)document.querySelector('[data-tab="kanji-parts"]').hidden=false;
  if(data.strokeStudy)document.querySelector('[data-tab="stroke-study"]').hidden=false;
  if(data.qualityExhibit)document.querySelector('[data-tab="exhibit"]').hidden=false;
  if(data.compositionStudio)document.querySelector('[data-tab="composition"]').hidden=false;
  if(data.imageLearning)document.querySelector('[data-tab="image-style"]').hidden=false;
  for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>route(b.dataset.tab);
  route(data.nativeAudit && location.hash==='#native-audit'?'native-audit':
    data.recognitionAudit && location.hash==='#recognition-audit'?'recognition-audit':
    data.strokeAudit && location.hash==='#stroke-audit'?'stroke-audit':
    data.writerAnalysis && location.hash==='#writer-analysis'?'writer-analysis':
    data.componentStyle && location.hash==='#component-style'?'component-style':
    data.kanjiHierarchy && location.hash==='#kanji-parts'?'kanji-parts':
    data.strokeStudy && location.hash==='#stroke-study'?'stroke-study':
    data.qualityExhibit && location.hash==='#exhibit'?'exhibit':'studio');
}).catch(e=>{workspace.setAttribute('aria-busy','false');workspace.append(el('p',{class:'error'},e.message));});
