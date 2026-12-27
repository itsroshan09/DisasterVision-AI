'use strict'
const $=id=>document.getElementById(id)
const labels=['No damage','Minor damage','Major damage','Destroyed']
const colors=['#21b997','#f4bd42','#f8873e','#ed5355']
const pct=x=>Math.round(x*100)+'%'
const canvas=$('map'), ctx=canvas.getContext('2d')
let current, batch=[], layer='damage', selected, drawing=false, start, busy=false
const text=(id,value)=>$(id).textContent=value
function option(parent,name,value){parent.add(new Option(name,value))}
labels.forEach((name,i)=>option($('filter'),name,i))
function read(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader()
    reader.onload=()=>resolve(reader.result)
    reader.onerror=()=>reject(Error('Cannot read '+file.name))
    reader.readAsDataURL(file)
  })
}
async function image(url){
  const img=new Image()
  img.src=url
  await img.decode()
  return img
}
function lock(value){
  busy=!!value
  $('loading').hidden=!busy
  text('loading',value)
  document.querySelectorAll('button,select').forEach(b=>b.disabled=busy)
}
async function analyze(urls,name,boxes=[],demo=false){
  const body=[0,1,2,3].map(i=>urls[i]?.split(',')[1]||'')
  body.push(boxes.map(b=>[b.x,b.y,b.w,b.h].join(',')).join(';'))
  const res=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:body.join('\n')})
  if(!res.ok)throw Error(await res.text())
  const data=await res.json()
  const images=await Promise.all(urls.slice(0,2).map(image))
  data.regions.forEach((r,i)=>{
    r.id=i+1
    r.review=''
    r.priority=r.level+Math.max(0,r.sar)*.5+r.change*.3
  })
  return {data,images,urls,name,demo}
}
function draw(){
  if(!current)return
  const {images:[a,b],data:{width:w,height:h,dx,dy,regions}}=current
  canvas.width=w; canvas.height=h
  ctx.drawImage(b,-dx,-dy)
  const scale=w/900
  if(layer==='compare'){
    const x=w*$('slider').value/100
    ctx.save();ctx.beginPath();ctx.rect(0,0,x,h);ctx.clip();ctx.drawImage(a,0,0);ctx.restore()
    ctx.fillStyle='white';ctx.fillRect(x,0,2*scale,h)
    return
  }
  for(const r of regions){
    if($('filter').value && r.level!==Number($('filter').value))continue
    const c=colors[r.level]
    if(layer==='heat'){
      const x=r.x+r.w/2,y=r.y+r.h/2,rad=Math.max(r.w,r.h)*1.35
      const grad=ctx.createRadialGradient(x,y,0,x,y,rad)
      grad.addColorStop(0,c+'ed');grad.addColorStop(1,c+'00')
      ctx.fillStyle=grad;ctx.fillRect(x-rad,y-rad,rad*2,rad*2)
    }else{
      ctx.fillStyle=c+'59';ctx.fillRect(r.x,r.y,r.w,r.h)
      ctx.strokeStyle=c;ctx.lineWidth=2.2*scale;ctx.strokeRect(r.x,r.y,r.w,r.h)
    }
  }
  if(selected){
    const r=selected
    ctx.strokeStyle='white';ctx.lineWidth=3*scale;ctx.strokeRect(r.x-3,r.y-3,r.w+6,r.h+6)
    ctx.font='bold '+15*scale+'px sans-serif'
    ctx.fillStyle='#102523';ctx.fillRect(r.x,r.y,40*scale,19*scale)
    ctx.fillStyle='white';ctx.fillText('#'+r.id,r.x+2*scale,r.y+15*scale)
  }
}
function setLayer(value){
  layer=value
  document.querySelectorAll('[data-layer]').forEach(el=>el.classList.toggle('active',el.dataset.layer===layer))
  $('slider').hidden=$('rightTag').hidden=layer!=='compare'
  text('tag',layer==='compare'?'BEFORE':layer==='heat'?'SEVERITY HEATMAP':'POST-EVENT')
  draw()
}
function review(){
  const rows=$('rows')
  rows.replaceChildren()
  const regions=[...current.data.regions].sort((a,b)=>b.priority-a.priority)
  for(const r of regions){
    if($('filter').value && Number($('filter').value)!==r.level)continue
    const row=rows.insertRow()
    row.id='row'+r.id
    row.classList.toggle('selected',selected===r)
    const btn=document.createElement('button')
    btn.textContent='#'+r.id
    btn.onclick=()=>{selected=r;setLayer('damage');review();canvas.scrollIntoView({block:'center'})}
    row.insertCell().append(btn)
    const cell=row.insertCell()
    const dot=document.createElement('i')
    dot.style.background=colors[r.level];cell.append(dot,labels[r.level])
    for(const value of [r.votes+' / 35',pct(r.change),r.sar<0?'—':pct(r.sar)])row.insertCell().textContent=value
    const select=document.createElement('select')
    select.setAttribute('aria-label','Review region '+r.id)
    option(select,'Unreviewed','')
    for(const label of [...labels,'Not a building','Uncertain'])option(select,label,label)
    select.value=r.review;select.onchange=()=>{r.review=select.value;printLabel.textContent=r.review||'Unreviewed'}
    const printLabel=document.createElement('span')
    printLabel.className='printLabel';printLabel.textContent=r.review||'Unreviewed'
    row.insertCell().append(select,printLabel)
    const remove=document.createElement('button')
    remove.textContent='Remove';remove.onclick=()=>{current.data.regions=current.data.regions.filter(x=>x!==r);show(current)}
    row.insertCell().append(remove)
  }
  if(!rows.children.length)rows.insertRow().insertCell().textContent='No matching regions. Draw a roof on the image or change the filter.'
}
function show(item){
  current=item; selected=null; drawing=false;start=null;text('edit','＋ Draw region')
  const {regions,custom,dx,dy,width,height,error,skipped}=item.data
  text('status','Local inference')
  text('mode',item.demo?'SYNTHETIC DEMO':'IMAGE ASSESSMENT')
  text('title',item.name);text('total',regions.length)
  text('meta',width+' × '+height+' px  ·  Offset '+dx+', '+dy+' px  ·  Residual '+error.toFixed(1))
  text('model',(custom?'Custom checkpoint':'Synthetic training data')+' · Random forest, 35 trees. Votes measure agreement, not probability. Verify all roof candidates.')
  $('bar').replaceChildren();$('legend').replaceChildren()
  labels.forEach((name,i)=>{
    const n=regions.filter(r=>r.level===i).length
    const segment=document.createElement('div')
    segment.style.background=colors[i];segment.style.flex=n
    if(n)$('bar').append(segment)
    const line=document.createElement('div')
    line.className='legend'
    line.innerHTML='<i style="background:'+colors[i]+'"></i>'+name+'<b>'+n+'</b><span>'+pct(n/(regions.length||1))+'</span>'
    $('legend').append(line)
  })
  const severe=regions.filter(r=>r.level>=2).length
  text('brief',regions.length?severe+' regions flagged as major or destroyed. Review the highest severity estimates first.'+(item.urls[2]?' SAR change contributes to ranking.':''):'No candidates found. Draw a rectangle around a roof to analyze it.')
  text('warning',(error>23?'High residual. Check alignment in Compare. ':'')+(skipped?skipped+' outside the overlap skipped. ':''))
  $('filter').value=''
  setLayer('damage');review()
}
async function run(work){
  if(busy)return
  lock('Analyzing imagery…')
  text('error','')
  try{await work()}catch(e){
    text($('dialog').open?'error':'warning',e.message)
    if(!current)text('status','Analysis unavailable')
  }finally{lock('')}
}
$('demo').onclick=()=>run(async()=>{
  const result=await analyze(scene(),'Riverside district',[],true)
  batch=[result];updateBatch();show(result)
})
$('upload').onclick=()=>$('dialog').showModal()
$('close').onclick=()=>$('dialog').close()
const files=id=>Array.from($(id).files).sort((a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true}))
for(const id of ['before','after'])$(id).onchange=()=>{
  const img=$(id).nextElementSibling
  if(img.src)URL.revokeObjectURL(img.src)
  if(files(id).length)img.src=URL.createObjectURL(files(id)[0])
  else img.removeAttribute('src')
  text('pairs',files('before').map((file,i)=>file.name+' → '+(files('after')[i]?.name||'?')).join('\n'))
}
const picker=document.createElement('select')
picker.setAttribute('aria-label','Batch result')
$('csv').before(picker)
function updateBatch(){
  picker.replaceChildren();picker.hidden=batch.length<2
  batch.forEach((item,i)=>option(picker,'Tile '+(i+1),i))
}
picker.onchange=()=>show(batch[Number(picker.value)])
$('form').onsubmit=e=>{
  e.preventDefault()
  run(async()=>{
    const a=files('before'),b=files('after'),ra=files('ra')[0],rb=files('rb')[0]
    if(a.length!==b.length||a.length>8)throw Error('Choose 1–8 matched pairs.')
    if(!!ra!==!!rb||ra&&a.length>1)throw Error('SAR requires both images and one optical pair.')
    const results=[]
    for(let i=0;i<a.length;i++){
      text('submit','Analyzing '+(i+1)+' / '+a.length)
      const input=[a[i],b[i],ra,rb].filter(Boolean)
      if(input.reduce((sum,f)=>sum+f.size,0)>23*1024*1024)throw Error('Maximum 23 MiB of images per assessment.')
      const urls=await Promise.all(input.map(read))
      const name=[$('name').value.trim(),a.length>1||!$('name').value.trim()?a[i].name:''].filter(Boolean).join(' · ')
      const result=await analyze(urls,name)
      result.data.files=input.map(f=>f.name)
      results.push(result)
    }
    batch=results;updateBatch();show(batch[0]);$('dialog').close()
  }).finally(()=>text('submit','Analyze imagery →'))
}
document.querySelectorAll('[data-layer]').forEach(el=>el.onclick=()=>{drawing=false;text('edit','＋ Draw region');setLayer(el.dataset.layer)})
$('slider').oninput=draw
$('filter').onchange=()=>{selected=null;review();draw()}
$('edit').onclick=()=>{
  if(!current)return
  drawing=!drawing;start=null
  setLayer('damage')
  text('edit',drawing?'Cancel drawing':'＋ Draw region')
}
function point(e){
  const rect=canvas.getBoundingClientRect()
  const zoom=Math.min(rect.width/canvas.width,rect.height/canvas.height)
  const coord=(pos,length,size)=>Math.max(0,Math.min(size,Math.round((pos-length/2)/zoom+size/2)))
  return {x:coord(e.clientX-rect.left,rect.width,canvas.width),y:coord(e.clientY-rect.top,rect.height,canvas.height)}
}
canvas.onpointerdown=e=>{
  if(busy||!current)return
  const p=point(e)
  if(drawing){start=p;canvas.setPointerCapture(e.pointerId);return}
  selected=current.data.regions.find(r=>p.x>=r.x&&p.y>=r.y&&p.x<=r.x+r.w&&p.y<=r.y+r.h&&(!$('filter').value||r.level===Number($('filter').value)))
  draw();review()
  if(selected)$('row'+selected.id).scrollIntoView({block:'nearest'})
}
canvas.onpointermove=e=>{
  if(!start)return
  const p=point(e);draw();ctx.strokeStyle='white';ctx.lineWidth=2
  ctx.strokeRect(start.x,start.y,p.x-start.x,p.y-start.y)
}
canvas.onpointercancel=()=>{start=null;draw()}
canvas.onpointerup=e=>{
  if(!start)return
  const p=point(e),r={x:Math.min(p.x,start.x),y:Math.min(p.y,start.y),w:Math.abs(p.x-start.x),h:Math.abs(p.y-start.y)}
  start=null;draw()
  if(r.w<3||r.h<3)return
  run(async()=>{
    const result=await analyze(current.urls,current.name,[r])
    const region=result.data.regions[0]
    if(!region)throw Error('Draw inside the overlapping area.')
    const list=current.data.regions
    region.id=1+Math.max(0,...list.map(v=>v.id))
    region.manual=true
    list.push(region);show(current);selected=region;draw();review()
  })
}
$('reset').onclick=()=>run(async()=>{
  if(!current||!confirm('Discard edits for this tile and repeat automatic detection?'))return
  const item=await analyze(current.urls,current.name,[],current.demo)
  item.data.files=current.data.files
  batch[batch.indexOf(current)]=item;show(item)
})
function download(file,content,type){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([content],{type}));a.download=file;a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}
$('csv').onclick=()=>{
  const lines=['tile,synthetic_scene,model,id,x,y,width,height,prediction,votes,changed_fraction,sar_change,review,manual']
  batch.forEach(({data,demo},i)=>data.regions.forEach(r=>lines.push([i+1,demo,data.custom?'custom':'synthetic',r.id,r.x,r.y,r.w,r.h,labels[r.level],r.votes,r.change,r.sar<0?'':r.sar,r.review,!!r.manual].join(','))))
  download('regions.csv',lines.join('\r\n'),'text/csv')
}
$('json').onclick=()=>download('assessment.json',JSON.stringify({labels,assessments:batch.map(({name,demo,data})=>({name,demo,...data}))},null,2),'application/json')
$('png').onclick=()=>canvas.toBlob(blob=>download('overlay.png',blob,'image/png'))
$('print').onclick=()=>window.print()
$('demo').click()
