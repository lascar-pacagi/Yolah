const fs=require('fs'), {execFileSync:run}=require('child_process');
process.chdir(__dirname);
const lang=process.argv[2]||'fr';
if(!['fr','en'].includes(lang))throw Error('node cadre.js fr | en');
const prefix=lang==='fr'?'':'en/',out=prefix+'maquettes/';
for(const dir of [out,'encadrees','cadres']) fs.mkdirSync(dir,{recursive:true});
const styles=require('./styles.json'),cards=Object.entries(require('./cartes.json'));
function esc(t){return String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')}
function fit(t,sz,max,space=0,face='Lato-Black'){
 if(!t)return sz;
 const width=Number(run('convert',['-font',face,'-pointsize',String(sz),'label:'+t,'-format','%w','info:']));
 return Math.min(sz,Math.floor(sz*(max-space*t.length)/width));
}
const rendered=new Set();
if(process.argv[3]!=='planches')
for(const [id,card] of cards){
 if(process.argv[3] && !process.argv.slice(3).some(key=>key===id||key===card.illustration))continue;
 const {nom,categorie,regle}=card[lang],{color,icon}=styles[card.style||id];
 if(!Array.isArray(regle)||regle.length>3)throw Error(id+' : une à trois lignes de règle');
 const t=nom.toUpperCase(),g=categorie.toUpperCase(),c=String(card.cout);
 const [title,group,cost,line1,line2]=[t,g,c,regle[0]||'',regle[1]||''].map(esc);
 const tracking=t.length>15?1:3;
 const szTitle=fit(t,76,592,tracking),szGroup=fit(g,39,506,6),szCost=fit(c,70,78);
 const szRule=Math.min(regle.length===3?37:44,...regle.map(l=>fit(l,44,886,0,'Lato-Medium')));
 if(szRule<32||szTitle<43||szGroup<26) console.warn(lang,id,szTitle,szRule,szGroup);
const svg=(sample,labels=sample)=>`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1024" height="1536" viewBox="0 0 1024 1536">
<defs>
<linearGradient id="gold" x2="95%" y2="30%"><stop stop-color="#976125"/><stop offset=".18" stop-color="#ffdf91"/><stop offset=".43" stop-color="#c89137"/><stop offset=".72" stop-color="#ffe4a0"/><stop offset="1" stop-color="#aa702c"/></linearGradient>
<linearGradient id="slate" x2="20%" y2="100%"><stop stop-color="#384457"/><stop offset=".25" stop-color="#141a25"/><stop offset=".8" stop-color="#263143"/><stop offset="1" stop-color="#111723"/></linearGradient>
<linearGradient id="enamel" x2="20%" y2="100%"><stop stop-color="${color}"/><stop offset="1" stop-color="#171a2a"/></linearGradient>
<clipPath id="window"><path d="M56 228L104 180H920L968 228V1208L916 1260H108L56 1208Z"/></clipPath>
</defs>
<rect x="4" y="4" width="1016" height="1528" rx="66" fill="url(#slate)" stroke="#0d1119" stroke-width="8"/>
<g fill="none" stroke="url(#gold)">
<rect x="18" y="18" width="988" height="1500" rx="54" stroke-width="7"/>
<rect x="33" y="33" width="958" height="1470" rx="41" stroke-width="2"/>
</g>
<g clip-path="url(#window)">
<rect width="1024" height="1536" fill="#3a3a3a"/>
${sample?'<image x="56" y="38" width="912" height="1368" xlink:href="data:image/png;base64,'+fs.readFileSync('originaux/'+card.illustration+'.png').toString('base64')+'"/>':''}
</g>
<path d="M56 228L104 180H920L968 228V1208L916 1260H108L56 1208Z" fill="none" stroke="url(#gold)" stroke-width="5"/>
<g fill="none" stroke="#d4a843" stroke-width="3">
<path d="M44 282V219L95 168H213M980 282V219L929 168H811 M44 1154V1217L99 1272H213 M980 1154V1217L925 1272H811"/>
</g>
<g transform="translate(128 110)">
<circle r="71" fill="#121725" stroke="url(#gold)" stroke-width="7"/>
<path d="M0 -59L42 -42L59 0L42 42L0 59L-42 42L-59 0L-42 -42Z" fill="url(#enamel)" stroke="${color}" stroke-width="3"/>
<path d="M0 -59L42 -42L32 -30L0 -42L-32 -30L-42 -42Z" fill="white" opacity=".32"/>
<circle r="42" fill="#151929" opacity=".64"/>
</g>
<g transform="translate(896 110)" stroke="${color}" stroke-width="8" stroke-linejoin="round" stroke-linecap="round" fill="none"><path d="${icon}"/></g>
<g fill="${color}"><path d="M218 1310L231 1297L244 1310L231 1323Z M780 1310L793 1297L806 1310L793 1323Z"/></g>
<path d="M74 1310H209M815 1310H950" stroke="url(#gold)" stroke-width="3"/>
${labels?`<g font-family="Lato" fill="#fff3d8" text-anchor="middle">
<text x="128" y="135" font-size="${szCost}" font-weight="900">${cost}</text>
<text x="512" y="135" font-size="${szTitle}" font-weight="900" letter-spacing="${tracking}">${title}</text>
<text x="512" y="1324" font-size="${szGroup}" font-weight="900" fill="${color}" letter-spacing="6">${group}</text>
<g fill="#f3f2ed" font-size="${szRule}" font-weight="500">${regle.map((l,i)=>`<text x="512" y="${regle.length===3?1378+i*45:regle.length===2?1398+i*57:1427}">${esc(l)}</text>`).join("")}</g></g>`:''}
</svg>`;
if(lang==='fr')fs.writeFileSync('cadres/'+card.illustration+'.svg',svg(false).replace('<rect width="1024" height="1536" fill="#3a3a3a"/>','').replace('fill="url(#slate)"','fill="url(#slate)" mask="url(#hole)"').replace('</defs>','<mask id="hole"><rect width="1024" height="1536" fill="white"/><rect width="1024" height="1536" clip-path="url(#window)" fill="black"/></mask></defs>'));
fs.writeFileSync(prefix+'carte.svg',svg(true));
run('gdk-pixbuf-thumbnailer',['-s','1536',prefix+'carte.svg',out+id+'.png']);
if(lang==='en'||rendered.has(card.illustration)){fs.unlinkSync(prefix+'carte.svg');continue;}
rendered.add(card.illustration);
fs.writeFileSync(prefix+'carte.svg',svg(true,false));
run('gdk-pixbuf-thumbnailer',['-s','1536',prefix+'carte.svg','encadrees/'+card.illustration+'.png']);
run('gdk-pixbuf-thumbnailer',['-s','1536','cadres/'+card.illustration+'.svg','cadres/'+card.illustration+'.png']);
fs.unlinkSync(prefix+'carte.svg');
}

const categories=['deplacement','blocage','trous','pieces','duree','temps','objectifs','contres'];
const aliases={cage:'blocage','saut-libre':'deplacement',meteores:'trous',blindage:'contres',annulation:'contres'};
const group=([key,c])=>c.style||aliases[key];
const unique=items=>items.filter(([,c],i)=>items.findIndex(([,k])=>(k.famille||k.illustration)===(c.famille||c.illustration))===i);
const all=categories.flatMap(cat=>cards.filter(x=>group(x)===cat));
const families=unique(all).filter(([,c])=>!(c.id>=104&&c.id<=109)&&c.id!==113);
function sheet(name,list,size,cols){
 run('montage',['-limit','memory','384MiB','-limit','map','512MiB',...list.map(([id])=>out+id+'.png'),'-background','#25272d','-depth','8','-tile',cols+'x','-geometry','x'+size+'+5+5',prefix+name+'-'+size+'.png']);
}
if(!process.argv[3]||['planches','comparaison'].includes(process.argv[3])){
 if(process.argv[3]!=='comparaison')sheet('apercu',families,200,9);
 const groups=[[20,21],[22,23],[26,27],[57,58,59,60,61],[62,63,64,65,66],[67,68,69],[78,79,80,81],[82,83,84,85],[86,87,88],[89,90,91,92]];
 function compare(label,rows,cols){
  const files=rows.flatMap(row=>Array.from({length:cols},(_,i)=>i>=row.length?'null:':out+cards.find(([,c])=>c.id===row[i])[0]+'.png'));
  run('montage',['-limit','memory','256MiB','-limit','map','512MiB',...files,'-background','#25272d','-depth','8','-tile',cols+'x','-geometry','133x200!+5+5',prefix+label+'-200.png']);
 }
 compare('variantes',[...groups,[112,113]],5);
 compare('toutes-variantes',[...groups,[24,25],[29,30],[54,55],[70,71],[72,73],[75,76],[93,94],[95,96],[103,104,105,106,107,108,109],[110,111],[112,113]].sort((a,b)=>a[0]-b[0]),7);
 if(process.argv[3]!=='comparaison')for(const size of [200,570]){
  for(const cat of categories){
   const list=all.filter(x=>group(x)===cat);
   sheet(cat,list,size,Math.ceil(Math.sqrt(list.length*1.35)));
  }
  sheet('blindages',cards.filter(([,c])=>c.id>=103&&c.id<=109),size,4);
  sheet('nouveautes',cards.filter(([,c])=>c.id>=110),size,3);
 }
}


