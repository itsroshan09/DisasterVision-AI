// Deterministic aerial-style illustration. Both images pass through the normal API.
function scene(){
  let seed=934
  const rand=()=> (seed=seed*16807%2147483647)/2147483647
  const canvas=document.createElement('canvas')
  canvas.width=960;canvas.height=600
  const g=canvas.getContext('2d')
  function rect(x,y,w,h,c){g.fillStyle=c;g.fillRect(x,y,w,h)}
  function dot(x,y,r,c){g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,7);g.fill()}
  rect(0,0,960,600,'#777e55')
  for(let i=0;i<6500;i++)dot(rand()*960,rand()*600,rand()*16,rand()<.5?'#384d3429':'#afab7125')
  for(let i=0;i<1800;i++){
    const x=rand()*960,y=rand()*600,r=3+rand()*10
    dot(x+4,y+5,r,'#14252170');dot(x,y,r,'#374e32');dot(x-2,y-2,r*.8,'#53683c')
    dot(x-3,y-4,r*.51,'#76854e')
  }
  const river=y=>662+54*Math.sin(y/125)
  for(let y=0;y<600;y++){
    const x=river(y)
    rect(x-62-rand()*8,y,130,1,'#96876a')
    rect(x-54-rand()*4,y,112,1,'#466768')
    rect(x-50,y,98,1,'#34585c')
    rect(x-46+rand()*80,y,rand()*15,1,'#68888165')
  }
  for(const x of [32,216,400,846]){
    rect(x-14,0,28,600,'#999174');rect(x-10,0,20,600,'#666765')
    for(let y=0;y<600;y+=15)rect(x,y,1,7,'#bcb598')
  }
  for(const y of [8,154,300,446,592]){
    rect(0,y-12,960,25,'#9c967c');rect(0,y-9,960,18,'#686967')
    for(let x=0;x<960;x+=16)rect(x,y,8,1,'#bcb598')
  }
  const roofs=[]
  for(let j=0;j<8;j++)for(const cx of [80,162,264,346,455,800,904]){
    const x=Math.round(cx+rand()*12-24),y=Math.round(30+j*73+rand()*9)
    if(x+48>river(y)-60&&x<river(y)+58||rand()<.13)continue
    const w=28+Math.floor(rand()*17),h=20+Math.floor(rand()*13)
    rect(x-8,y-7,w+18,h+17,'#898665')
    rect(x+7,y+8,w,h,'#303327')
    rect(x,y,w,h,['#ddd3bb','#d9c1a2','#c2ced3','#e4dfd8'][Math.floor(rand()*4)])
    rect(x,y,w,h/2,'#ffffff33');rect(x,y+Math.floor(h/2),w,1,'#fff5db')
    for(let i=1;i<w;i+=4)rect(x+i,y,1,h,'#77715d28')
    roofs.push({x,y,w,h})
  }
  function grain(){
    const img=g.getImageData(0,0,960,600)
    for(let i=0;i<img.data.length;i+=4){
      const noise=(rand()-.5)*24
      for(let j=0;j<3;j++)img.data[i+j]+=noise
    }
    g.putImageData(img,0,0)
  }
  grain()
  const pre=canvas.toDataURL()
  for(const {x,y,w,h} of roofs){
    const distance=Math.abs(river(y)-x)
    const fraction=rand()*(distance<260?1.32:distance<430?.55:.13)
    for(let i=0;i<w*fraction;i+=2)for(let j=0;j<h;j+=2){
      rect(x+i,y+j,2,2,['#483e33','#826952','#6c6254','#464e48','#9c937d'][Math.floor(rand()*5)])
    }
  }
  grain()
  return [pre,canvas.toDataURL()]
}
