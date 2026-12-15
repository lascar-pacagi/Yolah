import bpy as b, sys, os, random, math
from mathutils import Vector as V, Euler
from math import sin,cos,pi,radians
args=sys.argv[sys.argv.index('--')+1:]
pct=int(args[0])
root=os.getcwd()
names=['cage','saut-libre','meteores','blindage','annulation']
def col(h):
 return tuple(((int(h[k:k+2],16)/255+.055)/1.055)**2.4 for k in (0,2,4))+(1,)
def mat(name,h,metal=0,rough=.34,glow=0):
 m=b.data.materials.new(name);m.use_nodes=True;m.diffuse_color=col(h)
 bs=m.node_tree.nodes.get('Principled BSDF').inputs
 bs['Base Color'].default_value=col(h);bs['Metallic'].default_value=metal;bs['Roughness'].default_value=rough
 if glow:bs['Emission Color'].default_value=col(h);bs['Emission Strength'].default_value=glow
 return m
def finish(o,m,w=0,smooth=False):
 o.name=m.name;o.data.materials.append(m)
 if smooth:
  for f in o.data.polygons:f.use_smooth=True
 if w:
  z=o.modifiers.new('Chanfrein','BEVEL');z.width=w;z.segments=4;z.harden_normals=True
  z=o.modifiers.new('Normales','WEIGHTED_NORMAL');z.keep_sharp=True
 return o
def cube(p,size,m,w=.012):
 b.ops.mesh.primitive_cube_add(size=1,location=p)
 o=b.context.object
 for v in o.data.vertices:
  for k in range(3):v.co[k]*=size[k]
 return finish(o,m,w)
def cyl(p,r,h,m,w=.02):
 b.ops.mesh.primitive_cylinder_add(vertices=96,radius=r,depth=h,location=p)
 return finish(b.context.object,m,w,True)
def mesh(points,faces,m,w=0,smooth=False):
 a=b.data.meshes.new(m.name);a.from_pydata(points,[],faces);a.update()
 o=b.data.objects.new(m.name,a);sc.collection.objects.link(o);return finish(o,m,w,smooth)
def line(pts,m,r=.015,loop=False):
 if m==accent or m==core:r*=1.24
 a=b.data.curves.new(m.name,'CURVE');a.dimensions='3D';a.bevel_depth=r;a.bevel_resolution=3
 s=a.splines.new('POLY');s.points.add(len(pts)-1);s.use_cyclic_u=loop
 for v,p in zip(s.points,pts):v.co=(*p,1)
 o=b.data.objects.new(m.name,a);sc.collection.objects.link(o);o.data.materials.append(m);return o
def ring(p,r,m,w=.013):
 return line([V(p)+V((r*cos(i*pi/48),r*sin(i*pi/48),0)) for i in range(96)],m,w,True)
def sq(p,r,m,w=.016):
 line([V(p)+V((x*r,y*r,0)) for x,y in corners],m,w,True)
corners=[(-1,-1),(1,-1),(1,1),(-1,1)]
def light(p,power,size,h='ffffff',area=False):
 a=b.data.lights.new('Softbox' if area else 'Halo','AREA' if area else 'POINT')
 a.energy=power;a.color=col(h)[:3]
 if area:a.shape='DISK';a.size=size
 else:a.shadow_soft_size=size
 o=b.data.objects.new(a.name,a);sc.collection.objects.link(o);o.location=p;o.rotation_euler=(-V(p)).to_track_quat('-Z','Y').to_euler()
def xyz(t,z=0):return V((ord(t[0])-100.5,int(t[1])-4.5,z))
def disk(p,white,scale=1,angles=(0,0,0)):
 sc['white' if white else 'black']=sc.get('white' if white else 'black',0)+1
 rot=Euler(tuple(map(radians,angles)));q=rot.to_matrix()
 m=ivory if white else jet
 for z,r,h,a,w in [(.138,.438,.27,m,.065),(.122,.443,.026,steel if not white else dark,.009),(.264,.357,.016,m,.007)]:
  o=cyl(V(p)+q@V((0,0,z*scale)),r*scale,h*scale,a,w*scale);o.rotation_euler=rot
 o=ring((0,0,0),.368*scale,steel if not white else dark,.009*scale);o.location=V(p)+q@V((0,0,.266*scale));o.rotation_euler=rot
def shard(p,size,m):
 b.ops.mesh.primitive_ico_sphere_add(subdivisions=1,radius=size,location=p)
 o=finish(b.context.object,m);o.scale=(.52,.68,random.uniform(.9,2.1));o.rotation_euler=[random.random()*6 for _ in range(3)]
def scatter(p,n,r,h,m):
 for j in range(n):
  t=random.random()*6.28;d=random.uniform(.25,r)
  shard(p+V((cos(t)*d,sin(t)*d,random.random()**2*h)),random.uniform(.024,.115),random.choice(m))
def setup(i):
 global sc,well,jet,ivory,dark,gold,steel,tiles,abyss,accent,core,base,amber
 random.seed(500+i);b.ops.wm.read_factory_settings(use_empty=True);sc=b.context.scene
 b.context.preferences.filepaths.save_version=0
 sc.render.engine='CYCLES';sc.cycles.samples=3 if pct<100 else 7;sc.cycles.use_denoising=True;sc.cycles.max_bounces=3
 sc.render.resolution_x=1024;sc.render.resolution_y=1536;sc.render.resolution_percentage=pct
 sc.render.threads_mode='FIXED';sc.render.threads=8;sc.render.image_settings.file_format='PNG'
 sc.view_settings.view_transform='Khronos PBR Neutral'
 sc.world=b.data.worlds.new('Studio');sc.world.color=(.29,.30,.34)
 light((-3,-8,4),158,3,'fff9e9',True);light((-6,-6,12),1420,7,'fff3df',True);light((3,6,9),950,5,'d9e7ff',True);light((7,-5,4),250,5,'fff3df',True)
 cam=b.data.cameras.new('Yolah');cam.type='ORTHO';cam.lens=50
 o=b.data.objects.new('Caméra',cam);sc.collection.objects.link(o);sc.camera=o
 an=radians(40);az=radians(21)
 o.location=V((sin(az)*cos(an),-cos(az)*cos(an),sin(an)))*30
 o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
 sc.use_nodes=True;nt=sc.node_tree;nt.nodes.clear();src=nt.nodes.new('CompositorNodeRLayers');g=nt.nodes.new('CompositorNodeGlare');g.glare_type='FOG_GLOW';g.quality='HIGH';g.threshold=1.6;g.size=7 if pct==100 else 6
 out=nt.nodes.new('CompositorNodeComposite');nt.links.new(src.outputs[0],g.inputs[0]);nt.links.new(g.outputs[0],out.inputs[0])
 jet=mat('Obsidienne','191b25',.21,.32);ivory=mat('Porcelaine','f2efea',.06,.24)
 dark=mat('Anthracite','252739',.35);steel=mat('Platine','dfdfed',.64,.25)
 gold=mat('Or','f3b644',.61,.22);amber=mat('Bronze','a35b14',.68)
 tiles=[mat('Sable','e6c594'),mat('Noyer','986343')]
 well=mat('Paroi','252436',0,.66);abyss=mat('Puits','030307',0,1);base=mat('Ardoise','41495e',.28)
 accent=mat('Lueur',['a341ff','00d9ff','ff5506','ff1026'][i],.1,.23,3)
 core=mat('Étincelle',['e1acff','a5ffff','ffbf24','ffd398'][i],0,.25,5)
 floor=mat('Fond','3c3c3c',0,1,.65)
 cube((0,0,-1.45),(100,100,.1),floor)
 for z,r,h,m,w in [(-1.16,5.78,.45,dark,.14),(-1.01,5.79,.075,gold,.024),(-.904,5.7,.16,base,.05),(-.844,5.65,.054,gold,.015),(-.80,5.55,.09,base,.025)]:cyl((0,0,z),r,h,m,w)
 cube((0,0,-.7),(8.11,8.11,.16),dark,.045);cube((0,0,-.62),(8.08,8.08,.055),gold,.015)
def board(i,custom=None,rising=None):
 blk=['a6 c1 g7 h3','b8 h7 f4','a5 b2 h6 g1','a5 c2 g7 h3'][i].split()
 wh=['d4 b7 g2 f8','f7 c6 d3 f2','b7 g3 d1 f8','b7 f3 a2 g5'][i].split()
 holes=['a3 b3 c5 c4 c3 d5 d3 e5 e4 e3 g4 h6 f7 b2 f6 b8 h1','a8 e8 h8 d6 e6 f6 d5 e5 f5 g5 h5 d4 e4 g4 a3 a2 b2 d2 a1 g1 h1 a6','a8 d6 e6 f6 a3 b3 d4 e4 h4 c3 f5 g7 h8','a8 h8 b6 c6 d6 d4 e4 f4 g4 h4 b3 d2 g1'][i].split()
 if custom:blk,wh,holes=custom
 sc["wells"]=" ".join(holes)
 if rising=="traversee":
  muted=[mat("Sable ombré","ab8d6a"),mat("Noyer ombré","684230")]
  lit=[mat("Bleu clair","8ae0e0",.1,.4,.32),mat("Bleu sombre","247a95",.1,.4,.38)]
 assert len(set(holes+blk+wh))==len(holes+blk+wh) and len(blk)+(i==1)==len(wh)==4
 for x in range(8):
  for y in range(8):
   t=chr(97+x)+str(y+1);p=xyz(t)
   if rising=='forage' and t in ('d1','e1'):continue
   if t in holes:
    cube(xyz(t,-.58),(.998,.998,.095),abyss)
    for dx,dy in [(1,0),(0,1),(-1,0),(0,-1)]:
     cube(p+V((.481*dx,.481*dy,-.294)),(.038 if dx else 1,.038 if dy else 1,.56),well,.005)
   elif rising=="traversee":cube(xyz(t,-.296),(.985,.985,.59),(lit if y==3 else muted)[(x+y)%2],.037)
   else:cube(xyz(t,-.296),(.985,.985,.59),tiles[(x+y)%2],.037)
 for t in blk+wh:disk(xyz(t),t in wh)
def cage():
 for t in 'c3 d3 e3 c4 e4 c5 d5 e5'.split():
  p=xyz(t);sq(p,.451,accent,.022);light(xyz(t,.08),2,.22,'ad31ff')
  scatter(p,5,.43,.46,[base,accent,tiles[1]])
 sq(xyz('d4',.015),.482,accent,.016)
 for r in [.47]:ring(xyz('d4',.05),r,accent)
def saut():
 a=xyz('a6',.02);z=xyz('h3',.02)
 sq(a,.46,accent);sq(z,.45,accent)
 for r in [.33,.405]:ring(z,r,core,.021)
 def pos(t):return a.lerp(z,t)+V((0,0,(4*t*(1-t))**.69*7.5))
 for dr in [-2,-1,0,1,2]:
  line([pos(j/100)+V((0,dr*.07*sin(pi*j/100),dr*.115*sin(pi*j/100))) for j in range(101)],accent if dr else core,.032 if dr else .054)
 for j in range(60):
  shard(pos(random.random())+V([random.uniform(-.35,.35) for _ in range(3)]),random.uniform(.01,.045),accent)
 for p in (a,z):light(p+V((0,0,.32)),17,.21,'00ecff')
 disk(pos(.53),False,2.75,(11,-22,20))
 light(pos(.53)+V((0,-1,.35)),20,.35,'00edff')
def meteors():
 lava=mat('Magma','ec2601',.55,.37,.45)
 sunny=mat('Flamme','ff9d02',.58,.29,.88)
 ember=mat('Braise','ff5d01',.51,.35,.72)
 yellow=mat('Feu','ffda21',.44,.27,1.15)
 rock=mat('Basalte','372436',.21,.48)
 for idx,t in enumerate(['c3','f5']):
  p=xyz(t,.02);sq(p,.461,accent,.027)
  light(p+V((0,0,.24)),29,.25,'ff4402')
  # the debris around the new pit, not over it: the square pit stays visible
  for j in range(22):
   t=random.random()*6.28;d=random.uniform(.62,1.05)
   shard(p+V((cos(t)*d,sin(t)*d,random.random()**2*.55)),random.uniform(.024,.09),random.choice([tiles[0],tiles[1],rock,lava,sunny]))
  # the head high above and a little behind its square, so that it does not hide the pit
  direction=V((.30,.18,1)).normalized();c=p+direction*3.25
  for j in range(16):   # embers on the way down, from the head to the pit
   f=random.uniform(.15,.85);shard(p.lerp(c,f)+V([random.uniform(-.12,.12) for _ in range(3)]),random.uniform(.012,.035),random.choice([accent,core]))
  for j in range(10):
   phi=j*2.4
   offset=V((cos(phi),sin(phi),0))
   length=[5.6,5.75][idx] if j==0 else random.uniform(2.0,4.4)
   verts=[];faces=[]
   for k in range(31):
    f=k/30
    center=c+direction*(length*f+.30)+V((.04,.28,0))+offset*(.0 if j==0 else .23+.51*sin(f*pi))
    center+=V((.13*sin(9*f+j)+.21*f*sin(f*12+j),.07*cos(f*8+j),0))
    radius=(.59 if j==0 else .283)*(1-f)**.75+.002
    for u in range(10):
     ang=u*2*pi/10
     verts.append(center+V((cos(ang),sin(ang),0))*radius)
     if k:
      l=(k-1)*10+u;m=(k-1)*10+(u+1)%10
      faces.append((l,m,m+10,l+10))
   mesh(verts,faces,[sunny,lava,ember,ember,yellow][j%5],0,True)
  meteor_head(c,idx)
  for _ in range(26):
   shard(c+direction*random.uniform(.6,5)+V((random.uniform(-1,1),random.uniform(-.74,.74),0)),random.uniform(.013,.052),random.choice([accent,core]))
def shield(emblem=None):
 # Convex nested escutcheons with a midnight-blue enamel face.
 view=sc.camera.rotation_euler.to_matrix()
 origin=V((0,.24,4.55))
 center=origin+view@V((-.84,-1.15,1.96))
 intact_card(origin,view)
 rot=Euler((radians(-16),0,radians(7))).to_matrix()
 rim=[(0,3.18),(.78,2.8),(1.67,2.54),(2.62,2.37),(2.54,.34),(2.33,-.74),(1.91,-1.62),(1.16,-2.46),(0,-3.39)]
 rim+= [(-x,z) for x,z in rim[-2:0:-1]]
 def plate(s,depth,m,w):
  vs=[];faces=[];n=len(rim)
  for layer in [depth+.25,depth]:
   for x,z in rim:vs.append(center+rot@V((x*s,layer+.055*abs(x)*s,z*s)))
  vs.append(center+rot@V((0,depth,0)))
  for k in range(n):
   z=(k+1)%n;faces.extend([(k,z,z+n,k+n),(2*n,z+n,k+n)])
  faces.append(tuple(range(n)))
  mesh(vs,faces,m,w)
 plate(1,0,amber,.046);plate(.99,-.10,gold,.045);plate(.91,-.165,base,.03)
 plate(.884,-.197,gold,.02);plate(.78,-.285,dark,.026)
 plate(.746,-.33,gold,.018);plate(.725,-.37,mat('Émail bleu nuit','252f47',.48,.29),.015)
 for x,z in rim:
  if abs(x) in (0,2.62,1.91):
   b.ops.mesh.primitive_uv_sphere_add(radius=.083,location=center+rot@V((x*.833,-.235+.045*abs(x),z*.833)))
   finish(b.context.object,gold,0,True)
 if emblem:engrave(center,rot,emblem)
 # The incoming half of the same cut stops on the gold rim.
 point=center+rot@V((-1.31,-.25,1.67))
 fire=mat('Contre','ff0815',.15,.22,1.55)
 def loc(u,v,w=0):return point+view@V((u,v,w))
 slash(loc,fire,(-1,))
 light(loc(0,0,.7),39,.33,'ff1025')
 ruby=mat('Éclats de rubis','c40721',.44,.2,.3)
 for j in range(32):
  a=random.uniform(.4,4.75);r=random.uniform(.55,1.96)
  shard(loc(r*cos(a),r*sin(a),.62),random.uniform(.045,.15),random.choice([ruby,fire,gold,ruby]))
def intact_card(origin,view):
 lacquer=mat('Émail indigo','292056',.37,.26)
 trim=mat('Champagne','ffcf72',.57,.23,.15)
 def pt(x,y,z=0):
  angle=radians(-12)
  return origin+view@V((2.05+x*cos(angle)-y*sin(angle),.65+y*cos(angle)+x*sin(angle),z-.23*x-.35))
 def border(m,z):
  return [pt(x*(2.08-m-dx),y*(3.04-m-dy),z) for x,y in corners for dx,dy in ([(0,.2),(.2,0)] if x*y>0 else [(.2,0),(0,.2)])]
 for depth,m in [(-.09,gold),(0,lacquer)]:
  pts=border(0,depth-.12)+border(0,depth)
  faces=[tuple(reversed(range(8))),tuple(range(8,16))]
  faces.extend((k,(k+1)%8,(k+1)%8+8,k+8) for k in range(8))
  mesh(pts,faces,m,.035)
 for margin,w in [(.09,.046),(.216,.015)]:line(border(margin,.035),trim,w,True)
 for x,y in corners: corner_disc(pt,x,y,trim)
 initial_board(pt,trim)
def corner_disc(pt,x,y,trim):
 for r,h,m in [(.231,.036,trim),(.192,.049,jet if x==y else ivory)]:
  mesh([pt(x*1.52+r*cos(i*pi/24),y*2.50+r*sin(i*pi/24),h) for i in range(48)],[tuple(range(48))],m)
def initial_board(pt,trim,side=0,cut=None):
 # Inlay on the card, in its own local coordinates. Clip each layer to the tear.
 ink=mat('Encre noire','090913',0,.86)
 white=mat('Nacre','fffdf4',0,.56,.45)
 wood=[mat('Buis','efcd94',0,.7,.21),mat('Acajou','84442b',0,.74,.1)]
 def clip(poly,dist):
  out=[]
  for u,v in zip(poly,poly[1:]+poly[:1]):
   a,b=dist(*u),dist(*v)
   if (a<0)!=(b<0):
    t=a/(a-b)
    out.append(tuple(x+t*(y-x) for x,y in zip(u,v)))
   if b>=0:out.append(v)
  return out
 def paint(poly,z,m):
  poly=[(.74*x,cy+.74*(y-cy)) for x,y in poly]
  polys=[]
  if not side:polys=[poly]
  else:
   for (u,a),(v,b) in zip(cut,cut[1:]):
    p=clip(poly,lambda x,y:y-a)
    p=clip(p,lambda x,y:b-y)
    p=clip(p,lambda x,y:side*(x-u-(y-a)*(v-u)/(b-a)))
    if len(p)>=3:polys.append(p)
  if not polys:return
  pts=[];faces=[]
  for p in polys:
   faces.append(tuple(range(len(pts),len(pts)+len(p))))
   pts.extend(pt(x,y,z) for x,y in p)
  mesh(pts,faces,m)
 cy=.68
 def square(x,y,r,z,m):paint([(x+r*u,y+r*v) for u,v in corners],z,m)
 square(0,cy,1.676,.021,trim)
 square(0,cy,1.618,.025,ink)
 for x in range(8):
  for y in range(8):
   a=(x-3.5)*.4;d=(y-3.5)*.4+cy
   square(a,d,.195,.031,wood[(x+y)%2])
   cell=chr(97+x)+str(y+1)
   black=cell in ('a1','e4','d5','h8')
   if black or cell in ('a8','d4','e5','h1'):
    for r,z,m in [(.178,.038,white if black else ink),(.154,.044,ink if black else white)]:
     paint([(a+r*cos(i*pi/20),d+r*sin(i*pi/20)) for i in range(40)],z,m)
# HEAD
def meteor_head(c,idx):
 # A displaced shell. The same field drives the depth of the fissures and the heat.
 from mathutils import noise
 rng=random.Random(310+idx)
 seeds=[V([rng.gauss(0,1) for _ in range(3)]).normalized() for _ in range(34)]
 b.ops.mesh.primitive_ico_sphere_add(subdivisions=7,radius=1,location=c)
 m=mat('Croûte volcanique','291a19',.22,.55)
 ob=finish(b.context.object,m,0,False)
 ob.scale=(.88,.85,.92)
 heat=ob.data.attributes.new('chaleur','FLOAT','POINT')
 for v in ob.data.vertices:
  p=v.co.normalized()
  q=p+noise.noise_vector(p*3)*.125+noise.noise_vector(p*10)*.027
  d=sorted((q-s).length for s in seeds)
  width=.057+.036*noise.noise(p*3)
  gap=(d[1]-d[0])/width
  a=max(0,1-gap/2.5)
  heat.data[v.index].value=a
  v.co=p*(1+.127*noise.noise(p*2)+.052*noise.noise(p*6)+.015*noise.noise(p*22)-a*a*.09)
 nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
 attr=nt.nodes.new('ShaderNodeAttribute');attr.attribute_name='chaleur';attr.location=(-740,0)
 for n,(channel,colors) in enumerate([('Base Color',[(0,'201a20'),(.31,'492734'),(.57,'a32f0d'),(.9,'ff9a08')]),('Emission Color',[(0,'040000'),(.22,'170000'),(.47,'790c00'),(.63,'ff4200'),(.82,'ff9607'),(1,'ffbb25')])]):
  r=nt.nodes.new('ShaderNodeValToRGB');r.location=(-460,140-n*300)
  ramp=r.color_ramp;ramp.elements.remove(ramp.elements[1])
  for k,(t,color) in enumerate(colors):
   e=ramp.elements.new(t) if k else ramp.elements[0];e.color=col(color)
  nt.links.new(attr.outputs['Fac'],r.inputs[0]);nt.links.new(r.outputs[0],bs.inputs[channel])
 bs.inputs['Emission Strength'].default_value=2.15
 light(c+V((.15,-.5,-1.05)),29,.34,'ff4800')
 # Preserve the previous pseudorandom stream for the second flame.
 for _ in range(122):random.random()

# COUNTER
def counter():
 # Two halves of a single lacquered power card.
 lacquer=mat('Émail indigo','292056',.37,.26)
 ruby=mat('Éclats de rubis','c40721',.44,.2,.3)
 trim=mat('Champagne','ffcf72',.57,.23,.15)
 fire=mat('Contre','ff0815',.15,.22,1.55)
 origin=V((0,.24,4.55))
 view=sc.camera.rotation_euler.to_matrix()
 def loc(u,v,w=0):return origin+view@V((u,v,w))
 cut=[(-1.32,-3.04),(-.28,-1.49),(-.68,-1.37),(-.12,-.12),(-.78,.06),(-.51,1.26),(.66,1.67),(.39,1.78),(1.2,3.04)]
 for side in (-1,1):
  angle=radians(4*side)
  def pt(x,y,z=0):
   return loc(side*.51+x*cos(angle)-y*sin(angle),y*cos(angle)+x*sin(angle)+side*.08,z+side*.17*x)
  border=[(side*1.89,3.04),(side*2.08,2.85),(side*2.08,-2.85),(side*1.89,-3.04)]
  shape=cut+border
  def slab(z,m,w):
   n=len(shape)
   verts=[pt(x,y,z+d) for d in (-.12,0) for x,y in shape]
   faces=[tuple(range(n)),tuple(reversed(range(n,2*n)))]
   faces.extend((j,j+n,(j+1)%n+n,(j+1)%n) for j in range(n))
   if side<0:faces=[f[::-1] for f in faces]
   mesh(verts,faces,m,w)
  slab(-.08,gold,.04);slab(0,lacquer,.036)
  for margin,w in [(.09,.046),(.216,.015)]:
   line([pt(x,y,.035) for x,y in [(1.2-margin*.5,3.04-margin),(side*(1.85-margin),3.04-margin),(side*(2.08-margin),2.81-margin),(side*(2.08-margin),-2.81+margin),(side*(1.85-margin),-3.04+margin),(-1.32+margin*.57,-3.04+margin)]],trim,w)
  for y in (-1,1):corner_disc(pt,side,y,trim)
  initial_board(pt,trim,side,cut)
  line([pt(x,y,.07) for x,y in cut],fire,.066)
  line([pt(x,y,.13) for x,y in cut],core,.019)
 for j in range(65):
  y=random.uniform(-3.52,3.58);x=y*.41+random.uniform(-.42,.42)
  if .2<y<1.38:x=-.59+random.uniform(-.17,.17)
  shard(loc(x,y,random.uniform(.45,.7)),random.uniform(.026,.129),random.choice([ruby,fire,gold,base]))
 for side in (-1,1):
  for j in range(21):
   d=random.uniform(.38,2.5)
   shard(loc(side*(2.29+d*.7),side*d+random.uniform(-1.8,1.1),.3),random.uniform(.045,.209),random.choice([ruby,fire,gold,lacquer]))
 slash(loc,fire,(-1,1))
 light(loc(0,0,.7),39,.33,'ff1025')
 light(loc(0,-2.84,.71),24,.49,'ff0825')

def slash(loc,fire,sides):
 # Counterspell cuts across the existing tear.
 for s in sides:
  end=loc(3.66*s,-1.73*s,1.08)
  for w,z,m in [(.24,.91,fire),(.074,.97,core)]:
   mesh([loc(-.1,-w,z),loc(.1,w,z),end],[(0,1,2)],m)
 for j in range(12):
  a=j*pi/6
  mesh([loc(.11*cos(a+1.57),.11*sin(a+1.57),1),loc(-.11*cos(a+1.57),-.11*sin(a+1.57),1),loc(cos(a)*.58,sin(a)*.58,1)],[(0,1,2)],core)
# Déplacement. Les coordonnées désignent les cases avant l'effet.
# Origine, destination, trois autres noirs, quatre blancs, puits.
MOVES={
 'cavalier':('f6','d5','b7 g2 h5','a2 c2 f3 h7','b4 b5 c4 e6 e2 f2 g3 h4'),
 'franchissement':('c4','e4','a6 g7 g2','a2 a8 g6 h3','b6 c6 c7 d4 e2 f2 g3 g4'),
 'antipodes':('b2','g7','a5 c8 f1','a7 b6 g3 h5','b4 c4 c5 e2 f2 f6 g5 h4'),
 'forage':('d1','e1','b6 g2 g5','a2 b4 e7 h4','b7 c7 c4 d4 e1 f5 f6 g6'),
 'double-pas':('c3','e3','a5 b7 g6','a2 c7 f6 h2','b5 b6 c5 e7 f7 g3 g4 h5'),
 'ricochet':('a5','g5','b2 e3 h7','a7 d4 e1 h2','b3 b4 c2 d2 e4 f3 g2 g1'),
 'teleportation':('b3','g5','g4 a7 d2','b6 h2 d6 e7','b1 b2 c1 d4 e2 e5 f6 g6'),
 'saut-axe':('c3','f3','b6 e7 h5','a2 e3 g1 h7','b5 b4 c5 d3 d6 f6 g5 g6'),
 'levitation':('d1','g4','a5 b7 h1','a2 c6 f7 h6','b5 b6 c1 c4 d7 e1 f6 g6'),
 'traversee':('a4','h4','b7 d1 g7','a2 c4 f4 g2','b1 c2 d4 e4 e7 f7 g4 g6'),
 'acceleration':('b3','g3','a2 g5 g7','b2 b4 h5 h7','a1 b1 e1 f1 a5 b5 a7 b7'),
 'saut-libre':('a6','h3','b8 h7 f4','f7 c6 d3 f2','a8 e8 h8 d6 e6 f6 d5 e5 f5 g5 h5 d4 e4 g4 a3 a2 b2 d2 a1 g1 h1')
}
Z=V((0,0,1))
def tapered(pts,m,r=.075,base_width=.09):
 o=line(pts,m,r)
 for i,p in enumerate(o.data.splines[0].points):
  p.radius=base_width+(1-base_width)*i/(len(pts)-1)
 return o
def tip(p,d,size=.38,m=None,plane=None):
 d=d.normalized()
 v=(plane if plane is not None else Z).cross(d).normalized()
 pts=[p,p-d*size+v*size*.61,p-d*size*.72,p-d*size-v*size*.61]
 obj=mesh(pts,[(0,1,2,3)],m or accent)
 obj.modifiers.new('Biseau','SOLIDIFY').thickness=.038
def beam(a,b,w=.08,m=None):
 tapered([a,a.lerp(b,.55),b],m or accent,w,.22)
 tip(b+.035*Z,b-a,min(.47,(b-a).length*.43),m)
def arc(p,q,h):
 return [p.lerp(q,t)+V((0,0,4*t*(1-t)*h)) for t in (j/80 for j in range(81))]
def launch(p,n=11):
 sq(p,.45,accent,.024)
 for _ in range(n):
  t=random.random()*2*pi
  r=random.uniform(.1,.4)
  shard(p+V((r*cos(t),r*sin(t),random.uniform(-.31,.1))),random.uniform(.045,.108),random.choice([tiles[0],tiles[1],base]))
def target(p):
 ring(p,.507,accent,.045);ring(p,.445,core,.017)
 light(p+Z*.38,4,.2,'00dfff')
def spark(p,n=16,r=.46,m=None):
 for k in range(n):
  d=V((random.uniform(-1,1),random.uniform(-1,1),random.random())).normalized()
  shard(p+d*random.uniform(.12,r),random.uniform(.023,.055),m or random.choice([accent,core,gold]))
def hoop(p,rad,normal,m,w,start=0,end=2*pi):
 rot=V(normal).to_track_quat('Z','Y').to_matrix()
 line([p+rot@V((rad*cos(t),rad*sin(t),0)) for t in (start+(end-start)*k/96 for k in range(97))],m,w)
def lift_scene(A,B):
 # Open section in the front edge, with intact side and back walls.
 for x in (-2.5,2.5):cube((x,-3.48,-.68),(2.98,1.04,.23),base,.036)
 cube((0,.50,-.68),(8,6.99,.23),dark,.03)
 for x in (-2.5,2.5):cube((x,-3.48,-.739),(3,1.08,.055),gold,.012)
 for x in (-1,0,1):cube((x,-3.5,-1.21),(.059,.98,2.39),well,.017)
 for p in (A,B):
  cube((p.x,-3.01,-1.2),(.94,.05,2.35),abyss)
  for s in (-1,1):cube((p.x+.46*s,-4,-1.2),(.036,.05,2.34),gold,.007)
 for x in (-.34,.34):
  cube((B.x+x,-3.76,-1.45),(.096,.12,1.89),accent,.014)
 for z in (-2.02,-1.43,-.84):
  line([V((B.x+x,-4.02,z+y)) for x,y in [(-.22,0),(0,.22),(.22,0)]],core,.041)
 cyl((B.x,-3.5,-1.51),.21,1.79,steel)
 for z in (-2.1,-.65):cyl((B.x,-3.5,z),.31,.18,gold)
 cube((B.x,-3.5,-.435),(.92,.97,.32),tiles[0],.026)
 sq(V((B.x,-3.5,-.59)),.46,accent,.047)
 disk(B-Z*.31,False)
 target(B-Z*.298)
 light(B-Z*.91,15,.29,'00d8ff')
 # Broken tile fragments drop down the neighbouring shaft.
 for i in range(5):
  ang=i*2*pi/5
  pos=V((A.x+.195*cos(ang),-3.85+.08*sin(ang),-.29-i*.37))
  pts=[pos+V((x,y,z)) for z in (-.07,.08) for x,y in [(-.226,-.13),(.23,-.17),(.07,.22)]]
  mesh(pts,[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)],tiles[1],.015)
  shard(pos+V((-.14,-.066,-.18)),.112,tiles[0])
 beam(A+Z*.56,B+Z*.56,.065)
def dominoes(holes,others,a):
 free={f+str(i) for f in 'abcdefgh' for i in range(1,9)}-set(holes+others)
 free.discard(a)
 assert len(free)%2==0
 link=mat('Lien doré','ffb924',.48,.33,.62)
 low=mat('Lien mat','9c733c',.36,.6)
 while free:
  t=min(free);u=chr(ord(t[0])+1)+t[1]
  if t=='a3':u='a4'
  assert u in free,(t,u)
  free.difference_update([t,u])
  p=xyz(t,.031);q=xyz(u,.031)
  if t[1]=='3' and t!='a3':p.y-=.37;q.y-=.37
  x=p.lerp(q,.25);y=p.lerp(q,.75)
  hot=t[1]=='3' and t!='a3'
  line([x,y],link if hot else low,.023 if hot else .009)
  for v in (x,y):cyl(v,.051 if hot else .027,.018,link if hot else low,.004)
def move_scene(key):
 a,b,bl,wh,h=MOVES[key]
 blk=bl.split();white=wh.split();holes=h.split()
 assert len(set(blk+white+holes+[a]))==len(blk+white+holes)+1
 assert b not in blk+white and (b in holes)==(key=='forage')
 if key!='levitation':holes.append(a)
 if key=='double-pas':holes.append('d3')
 if key=='forage':holes.remove(b)
 cam=sc.camera
 if key=='forage':
  for o in sc.objects:
   if o.type=='MESH':
    if len(o.data.vertices)==8 and o.name.startswith(('Or','Anthracite')):o.hide_render=True
    o.location.z-=1.85
 board(1,(blk,white,holes),key)
 A=xyz(a,.04);B=xyz(b,.04)
 honey=mat('Or lumineux','ffb331',.56,.21,.53)
 if key!='levitation':launch(A)
 if key!='forage':target(B)
 if key not in ('saut-libre','franchissement','forage','acceleration','levitation'):disk(B+Z*(.25 if key=='teleportation' else .025),False)
 if key=='forage':lift_scene(A,B)
 elif key=='cavalier':
  C=xyz('d6',.115)
  line([A,C,B],dark,.155)
  A+=Z*.1;C+=Z*.13;B+=Z*.1
  tapered([A,C],accent,.096,.32)
  line([C,B],accent,.098)

  cyl(C,.26,.133,honey,.024);cyl(C+Z*.077,.122,.042,dark,.012)
  tip(C.lerp(B,.55)+Z*.11,B-C,.39)
 elif key=='levitation':
  # Protect the starting tile, with a bright lip above its two neighbouring holes.
  P=A+Z*.31
  cube(P-Z*.12,(1.055,1.055,.265),tiles[1],.032)
  for d,r,m in [(-.26,.55,accent),(-.11,.55,gold),(.01,.52,core)]:sq(P+Z*d,r,m,.026)
  for j in range(24):
   t=random.uniform(0,2*pi)
   u=V((.47*cos(t),.47*sin(t),0))
   z=random.uniform(.13,1.13)
   tapered([P+u+Z*z,P+u+Z*z*.42],accent,.019)
  light(P+Z*.45,10,.31,'37efff')
  beam(P,B+Z*.15,.055)
  tip(P.lerp(B,.58)+Z*.13,B-P,.46)
  for j in range(3):ring(B+Z*(.12+j*.135),.59-.067*j,accent,.028)
  disk(B+Z*.53,False)
 elif key=='acceleration':
  dominoes(holes,blk+white,a)
  for sign in (-1,1):
   for j in range(3):
    pts=[]
    for k in range(31):
     t=k/30
     pts.append(A.lerp(B,t)+V((j*.093*(1-t),sign*(.415-.19*t+.059*j),.18+.16*t+.105*sin(t*pi))))
    tapered(pts,core if j==0 else accent,.052 if j<2 else .022)
  first=set(sc.objects)
  disk(B+Z*.15,False,1,(4,-17,0))
  sc.render.use_motion_blur=True;sc.render.motion_blur_shutter=.38
  for obj in set(sc.objects)-first:
   p=obj.location.copy()
   for frame in (0,1,2):
    obj.location=p+V((.26*(frame-1),0,0));obj.keyframe_insert(data_path='location',frame=frame)
  sc.frame_set(1)
 elif key=='franchissement':
  sq(xyz('d4',.045),.46,gold,.061)
  pts=arc(A,B,2.28)
  for dy in (-.12,0,.12):tapered([p+V((0,dy,0)) for p in pts],accent,.05,.22)
  disk(pts[38],False,1.77,(10,-17,9))
  tip(pts[75],pts[76]-pts[74],.43,accent,V((0,-1,.4)))
 elif key=='saut-libre':
  def pos(t):return A.lerp(B,t)+Z*(4*t*(1-t))**.69*7.5
  for dr in [-2,-1,0,1,2]:
   tapered([pos(j/100)+V((0,dr*.07*sin(pi*j/100),dr*.115*sin(pi*j/100))) for j in range(101)],accent if dr else core,.046 if dr else .056,.29)
  for j in range(43):
   shard(pos(random.random())+V([random.uniform(-.31,.31) for _ in range(3)]),random.uniform(.01,.045),accent)
  disk(pos(.53),False,2.75,(11,-22,20))
  light(pos(.53)+V((0,-1,.35)),20,.35,'00edff')
  tip(pos(.94),pos(.945)-pos(.93),.64,accent,V((0,-1,.6)))
 elif key=='double-pas':
  C=xyz('d3',.04)
  launch(C)
  for start,end in ((A,C),(C,B)):
   pts=arc(start,end,2.91)
   tapered(pts,accent,.066,.26)
   tip(pts[73],pts[74]-pts[72],.36,accent,V((0,-1,.6)))
 elif key.startswith('ricochet'):
  C=xyz('d8',.13)
  path=[A,C]
  if key=='ricochet-21':
   D=xyz('h4',.13);path.append(D)
   cube(D+V((.47,0,.07)),(.15,1.81,.44),gold,.047)
   spark(D,34,.77,honey);light(D+Z*.44,34,.22,'ffad15')
  path.append(B)
  tapered(path,accent,.122,.52)
  for dy in [-.16,.16]:line([p+V((0,dy,0)) for p in path],accent,.023)
  cube(C+V((0,.48,.07)),(1.95,.15,.44),gold,.047)
  spark(C,34,.77,honey);light(C+Z*.44,34,.22,'ffad15')
  tip(path[-2].lerp(B,.79)+Z*.064,B-path[-2],.54)
 elif key=='teleportation':
  for j,p in enumerate([A,B]):
   n=V((-.47 if j else .47,-1,.18));ctr=p+Z*1.55
   for r,m,w in [(1.54,gold,.084),(1.39,accent,.101),(1.26,core,.024)]:
    hoop(ctr,r,n,m,w)
   for k in range(8):hoop(ctr,1.68,n,accent,.042,k*pi/4,k*pi/4+.48)
   spark(ctr,17,1.5);light(ctr,18,.44,'00efff')
  G=xyz('g4',.05)
  ring(G,.48,honey,.033)
  line(arc(B+Z*.38,G+Z*.28,.39),honey,.036)
  beam(A+Z*1.48,B+Z*1.48,.024)
 elif key=='saut-axe':
  C=xyz('d3',.047);D=xyz('e3',.047)
  for p in (C,D):
   sq(p,.45,gold,.034)
   line([p+V((0,-.55,.02)),p+V((0,-.88,.02))],honey,.065)
  pts=arc(A,B,1.4)
  tapered(pts,accent,.091,.29)
  tip(pts[71],pts[72]-pts[70],.44,accent,V((0,-1,.4)))
 elif key=='traversee':
  for y in [-.48,.48]:
   line([p+V((0,y,.055)) for p in (A,B)],accent,.044)
  for i in range(1,7):
   line([A+V((i,-.44,.02)),A+V((i,.44,.02))],accent,.012)
  beam(A+Z*.39,B+Z*.39,.035)
  tip(A.lerp(B,.75)+Z*.45,B-A,.55)
  for p in [A,B]:hoop(p+Z*.52,.85,(1,-.38,0),gold,.06)
 elif key=='antipodes':
  C=(A+B)/2+Z*.16
  cyl(C,.32,.16,gold,.052)
  cyl(C+Z*.09,.18,.04,dark)
  for s in [-1,1]:
   pts=[C+V((s*1.26*cos(t*.041),s*1.26*sin(t*.041),.13)) for t in range(64)]
   tapered([p-Z*.065 for p in pts],dark,.157,.21)
   tapered(pts,honey,.12,.17)
   tip(pts[-1]+Z*.115,pts[-1]-pts[-2],.74,honey)
  for j,p in enumerate([A,B]):
   for k in range(54):
    a0=random.uniform(0,2*pi);r=random.uniform(.24,.56)
    pos=p+V((cos(a0)*r,sin(a0)*r,random.random()**2*1.37))
    shard(pos,random.uniform(.028,.113),random.choice([accent,jet,jet,gold]))
   for k in range(2):ring(p+Z*(.39+k*.42),.613-.1*k,accent,.017)
  for j in range(24):
   t=random.uniform(.09,.91)
   if abs(t-.5)>.22:shard(A.lerp(B,t)+Z*.16,.046,accent)
  tip(A.lerp(B,.85)+Z*.18,B-A,.35)


names.extend(k for k in MOVES if k!='saut-libre')
b.context.preferences.filepaths.save_version=0

# Les coordonnées indiquent la situation représentée. Les déplacements normaux
# sont notés départ-arrivée. Les effets avant glissade sont montrés seuls.
NEW={}
HEIGHT={}
EMBLEMS=['deplacement','blocage','trous','pieces','duree','objectifs']
def add(name,caption,black='',white='',holes='',close='',rise='',slide='',cy=-.39,reserve=''):
 NEW[name]=(family,caption,black,white,holes,close,rise,slide,reserve)
 HEIGHT[name]=cy
family='blocage'
add('sillage','c4 → g4. La case b4 se dérobe dans le sillage.','g4',close='b4',slide='c4g4')
add('flanc','c2 → c6. Le volet latéral fait tomber d6 à droite.','c6',close='d6',slide='c2c6')
add('eclipse','b3 → c3. Le disque occulte f6, à l’opposé de c3.','c3',close='f6',slide='b3c3',cy=.48)
add('entrave','Les deux mâchoires ferment c4 et e4 autour du blanc d4.',white='d4',close='c4 e4')
add('cloison','d4 et e4 s’effondrent côte à côte près du noir c3.','c3',close='d4 e4')
add('empreinte','b2 → e5. Le sceau du disque enfonce f4.','e5',close='f4',slide='b2e5',cy=.23)
add('tempo','Le balancier bat une fois sur d4, qui se ferme sans glissade.',close='d4',cy=.49)
add('impact','Le poing de pierre frappe e4, à côté du noir d4.','d4',close='e4',cy=.22)
add('nasse','Le filet se resserre sur e4. Les deux dernières sorties d4 et f4 disparaissent.',white='e4',holes='d3 e3 f3 d5 e5 f5',close='d4 f4')
family='trous'
add('eclat','Une seule étoile éclate au-dessus de d4. La dalle tombe.',close='d4',cy=.4)
add('source','c4 → g4. Une fontaine fait remonter c3 près du départ.','g4',rise='c3',slide='c4g4')
add('ecluse','c4 → f4. Le battant ferme b4 et le second ouvre g4.','f4',close='b4',rise='g4',slide='c4f4')
add('glissement','Le puits de b3 se déplace en g6. Une dalle revient en b3.',close='g6',rise='b3')
add('pont','Une passerelle à arche rétablit deux dalles d4 et e4.',rise='d4 e4')
add('passerelle','Le pont-levis du noir c4 rend sa dalle à d4.','c4',rise='d4')
add('decalage','d2 → d5. Autour de l’arrivée, c5 remonte et e5 cède.','d5',close='e5',rise='c5',slide='d2d5')
add('ouverture','b4 → e4. Les portes s’écartent et f4 se rouvre.','e4',rise='f4',slide='b4e4')
add('sablier','Le sable remonte avec la dalle de d4 près du noir c3. Aucune glissade.','c3',rise='d4',cy=.68)
add('puits','Le treuil hisse la dalle de d4, près du noir e3.','e3',rise='d4',cy=.51)
add('taquin','La dalle e4 coulisse vers d4. Le trou va vers e4, près du noir d3.','d3',rise='d4',close='e4')
add('galerie','b4 → d4. Deux cintres signalent la réouverture de e4 et f4 devant le disque.','d4',rise='e4 f4',slide='b4d4')
add('abnegation','Le noir b4 cède c3 et c5. Le noir g4 récupère f3 et f5.','b4 g4',close='c3 c5',rise='f3 f5')
family='pieces'
add('permutation','b4 → d4, puis échange avec le blanc e4. Noir finit en e4, blanc en d4.','e4','d4',slide='b4d4')
add('refoulement','b4 → d4. Le blanc en e4 est poussé en f4, e4 se creuse.','d4','f4',holes='e4',slide='b4d4')
add('aspiration','c4 → g4. Le blanc de b4 prend c4 et b4 devient un puits.','g4','c4',holes='b4',slide='c4g4')
add('choc','b3 → d3. Le blanc de e3 est repoussé en f4, de travers.','d3','f4',holes='e3',slide='b3d3')
add('sommation','b2 → e2. Le blanc d5 devra quitter sa case au prochain tour.','e2','d5',slide='b2e2',cy=.4)
add('echange','Le blanc est joué de b5 vers f5. La flèche dorée prévoit le retour de contrôle sur le noir g3 vers c3.','g3','f5',slide='b5f5')
family='duree'
add('givre','Après b2 → e2, les blancs b5 d4 f5 g3 sont gelés pour un tour.','e2','b5 d4 f5 g3',slide='b2e2')
add('bouclier','b4 → d4. La coupole couvre le voisinage de d4 pour le prochain tour adverse.','d4',slide='b4d4')
add('embargo','b2 → e2. Le sceau suspend les cartes du blanc e4 ou en pénalise le jeu.','e2','e4',slide='b2e2',cy=.63)
add('directions','b2 → d2. Les rails orthogonaux et diagonaux autour de e5 sont les alternatives Tour et Fou. Les butées figurent Lenteur.','d2','e5',slide='b2d2')
add('roi','b2 → d2. Le blanc e5 est couronné et traqué. Il lui reste d5 et f5.','d2','e5',holes='d4 e4 f4 d6 e6 f6',slide='b2d2',cy=.42)
add('zone','d4 et e4 sont interdites au blanc d6. Le noir joue b2 → e2.','e2','d6',slide='b2e2')
add('cadrans','b2 → d2. Les quarts nord-ouest et sud-est sont éteints.','d2','g7',slide='b2d2')
family='temps'
add('machine','Le mécanisme ramène le noir de f4 en c4 et le blanc de b6 en e6. Les aiguilles reculent.','c4','e6',cy=.63)
add('zugzwang','Le noir c4 reste en place. La main passe au blanc f4.','c4','f4',cy=.28)
add('attente','Le noir d4 attend sans bouger. Neuf puits laissent 47 cases libres.','d4 c2 h8 h2','b2 b4 b8 g3',holes='b6 c6 c7 d1 e1 f2 g6 g7 h5',cy=.52)
family='objectifs'
add('alignement','Trois noirs b3, d5, f7 sont alignés sur une diagonale.','b3 d5 f7')
add('geolier','Le blanc d4 est isolé par sept puits et le noir e4.','e4','d4',holes='c3 c4 c5 d3 d5 e3 e5')
add('dernier-mot','Le noir vient de jouer c3 → d3. Il ne reste aucune case libre.','d3 a6 h4 b2','h8 c6 g2 a4',holes='*',slide='c3d3',cy=.45)
add('territoire','Huit cases libres c3 à e5 autour du noir d4, sans voisin blanc.','d4',holes='b2 b3 b4 b5 b6 c2 c6 d2 d6 e2 e6 f2 f3 f4 f5 f6')
add('cibles','Les deux cases visées c4 et f5 sont accessibles depuis c2 et f7.','c2 f7')
add('fraternite','Un groupe continu de quatre noirs c3 d4 e4 f3. Les traits montrent les contacts.','c3 d4 e4 f3')
family='contres'
add('reparation','Le trou adverse d4 est réparé par deux agrafes et une dalle neuve.',rise='d4',cy=.33)
add('riposte','c4 se rouvre à côté du noir d4. Le blanc f5 est gelé.','d4','f5',rise='c4')
add('contre-terrain','Le terrain revient à son état précédent. c4 se rouvre et f4 se referme.',rise='c4',close='f4',cy=.38)
add('sanction','b4 → f4. Quatre jetons dorés figurent les points de la glissade.','f4',slide='b4f4',cy=.38)
add('joker','La carte du blanc e4 pivote pour prendre les couleurs du noir c3.','c3','e4',cy=.95)
add('rappel','Le blanc de g4 revient en c4. Sa case d’arrivée g4 se creuse.',white='c4',close='g4')
add('macon','La truelle restaure c3 et d3. f4 se ferme au contact du blanc g4.',white='g4',rise='c3 d3',close='f4',cy=.38)
add('eboulement','Le front de débris referme d4 et e4 que l’adversaire avait rouvertes.',close='d4 e4',cy=.52)
add('ancrage','L’ancre ramène en d4 un noir poussé en f4. f4 est libérée.','d4',cy=.55)
add('liberation','Les maillons qui retenaient le noir d4 se brisent.','d4',cy=.27)
add('sabotage','La roue brisée annule Alignement avant que g5 ne rejoigne b4 et e4.',white='b4 e4 g5',cy=.72)

family='trous'
add('rempart','c2 → f2. Le blanc d1 avait trois sorties entre les puits c1 et e1. Les trois dalles c2 d2 e2 tombent et ferment la poche contre le bord.','f2 b6 g7 h4','d1 d7 b4 g5','c1 e1 c6 c5 d5 f6 f7 g3 h3',close='c2 d2 e2',slide='c2f2',cy=-1.24)
add('percee','d2 → d7. Le disque traverse les puits d3, d4 et d5. Seul ce couloir remonte.','d7',holes='a4 b4 c4 e4 f4 g4 h4 c3 e3 c5 e5',rise='d3 d4 d5',slide='d2d7')
add('explosion','Les huit puits autour de d4 remontent. La flèche vers g4 suggère la glissade suivante.','d4',rise='c3 c4 c5 d3 d5 e3 e4 e5')
family='pieces'
for brise in [False,True]:
 add('belier-brisant' if brise else 'belier','a4 → c4. Le blanc d4 est poussé jusqu’en g4 devant le puits h4. '+('d4 s’effondre.' if brise else 'd4 reste libre.'),'c4','g4','h3 h4 h5 b6 c7 d7 f1 g1 g2',close='d4' if brise else '',slide='a4c4')


def engrave(center,rot,emblem):
 paths={
 'deplacement':[[(-1.32+2.6*t,-.68+4.9*t-4.32*t*t) for t in (i/40 for i in range(41))],[(1.27,.79),(1.3,-.17),(.29,-.25)]],
 'blocage':[[(x,-.97),(x,.97)] for x in [-.95,0,.95]]+[[(-1.25,z),(1.25,z)] for z in (-.51,.51)],
 'trous':[[(-1.26,0),(0,.75),(1.26,0),(0,-.75),(-1.26,0),(-1.26,-.53),(0,-1.28),(1.26,-.53),(1.26,0)],[(0,1.43),(0,.36)]],
 'pieces':[[(-1.34,.4),(1.2,.4),(.45,1.1)],[(1.34,-.4),(-1.2,-.4),(-.45,-1.1)]],
 'duree':[[(1.23*cos(i*pi/40),1.23*sin(i*pi/40)) for i in range(81)],[(0,.8),(0,0),(.59,-.41)]],
 'objectifs':[[(0,1.44),(1.25,0),(0,-1.44),(-1.25,0),(0,1.44)],[(-.44,0),(-.1,-.38),(.54,.42)]]}
 for pts in paths[emblem]:
  for w,y,m in [(.188,-.40,abyss),(.128,-.47,gold),(.034,-.59,mat('Incrustation','ffdc83',.35,.27,.68))]:
   line([center+rot@V((x,y+.055*abs(x),z+.12)) for x,z in pts],m,w)


X=V((1,0,0));Y=V((0,1,0))
def layout(k,A,B,H,C,D,slide,reserve):
 # Les mouvements décoratifs sont produits à rebours. Chaque piste est une suite de pas unitaires.
 seed='belier' if k.startswith('belier') else k
 rng=random.Random('Yolah-V10-'+seed)
 def dist(a,b):return max(abs(ord(a[0])-ord(b[0])),abs(int(a[1])-int(b[1])))
 protected=reserve.split()+C+D+A+B
 if slide:
  start,end=slide[:2],slide[2:]
  steps=dist(start,end)
  for j in range(steps+1):
   protected.append(chr(ord(start[0])+(ord(end[0])-ord(start[0]))*j//steps)+str(int(start[1])+(int(end[1])-int(start[1]))*j//steps))
 extra={'echange':'c3 d3 e3 f3','cibles':'c3 c4 f5 f6','explosion':'f4 g4','percee':'d6','belier':'d4 e4 f4','rempart':'a2 b2 g2 c3 d3 e3','ancrage':'e4 f4','sabotage':'g4','zone':'c4 e4 f4 c5 d5 e5','roi':'d4 e4 f4 d5 f5 d6 e6 f6','machine':'b6 c6 d6 e6 c4 d4 e4 f4 b2 c2 d2 e2 f2 g2','fraternite':'c3 d4 e4 f3 a7 h7','abnegation':'a3 a4 a5 b3 b5 c3 c4 c5 f3 f4 f5 g3 g5 h3 h4 h5','bouclier':'d4','directions':'c4 f4'}
 protected+=extra.get(seed,'').split()
 field=[f+r for f in 'abcdefgh' for r in '12345678' if f+r not in H+protected and not ('c'<=f<='f' and '3'<=r<='6')]
 rng.shuffle(field)
 field.sort(key=lambda t:sum(dist(t,x)<2 for x in protected))
 support=[]
 for i in range(4):
  for group in [A,B]:
   if len(group)<=i:
    cell=field.pop(0);support.append(cell);group.append(cell)
 if k in ['bouclier','machine','directions','roi','zone','fraternite','cadrans','abnegation','attente','dernier-mot','territoire','percee','belier','belier-brisant']:return
 # Petites pistes indépendantes en retrait des deux bords du fond.
 rng.shuffle(support)
 if not support:return
 forbidden=protected+H
 pool={s for s in field if s[0]!='a' and s[1]!='8' and all(dist(s,p)>1 for p in forbidden)}
 for s in ['c3','c4','c5','c6','d3','d6','e3','e6','f3','f4','f5','f6']:
  if s not in A+B+H and all(dist(s,p)>1 for p in forbidden):pool.add(s)
 trails=[]
 for start in support:
  head=start;trail=[]
  for step in range(rng.choice([2,3,3,4])):
   options=sorted(t for t in pool if dist(t,head)==1 and sum(dist(t,x)==1 for x in trail)<=1)
   if not options:break
   head=rng.choice(options);pool.remove(head);trail.append(head)
  if len(trail)<2:pool.update(trail);continue
  trails.append(trail);H.extend(trail)
  pool={s for s in pool if min(dist(t,s) for t in trail)>1}
  if len(trails)==3 or sum(map(len,trails))>=7:break


VARIANTS={'bouclier':[22,23],'machine':[26,27],'embargo':[57,58,59,60,61],'directions':[62,63,64,65,66],'abnegation':[67,68,69],'roi':[78,79,80,81],'zone':[82,83,84,85],'fraternite':[86,87,88],'cadrans':[89,90,91,92]}
DURATIONS={19:1,22:1,23:1,57:4,58:4,59:4,60:2,61:6,62:3,63:3,64:4,65:4,66:3,78:3,79:5,80:3,81:5,82:3,83:5,84:3,85:5,89:3,90:5,91:3,92:5}
VAR={'givre':('givre',19)}
for group,nums in VARIANTS.items():
 for i in nums:
  name=group if i==nums[0] else group+'-'+str(i)
  VAR[name]=(group,i);NEW[name]=NEW[group];HEIGHT[name]=HEIGHT[group]
def variant(group,idx,values):
 fam,caption,black,white,old,close,rise,slide,reserve=values
 if group=='bouclier':
  size=3 if idx==22 else 5
  caption=f'b4 → d4. La coupole couvre le carré {size} × {size} centré en d4 pendant un tour adverse.'
  black='d4 a6 g7 h3';white='a3 b8 g5 f8';old='b7 c7 d7 f1 g2 h2 h6'
 if group=='machine':
  black='c4 b2 a6 g7';white='e6 g2 a4 h6';old='b3 c3 d3 d7 e7 f7 h4 h5';caption='Retour fantôme f4 → c4 et b6 → e6'+(' puis e2 → b2 et g5 → g2.' if idx==27 else '.')
 if group=='embargo':
  caption='b2 → e2. Le blanc e4 risque de perdre deux points par carte.'
  if idx==58:caption='b2 → e2. La carte barrée interdit les cartes adverses.'
  if idx==59:caption='b2 → e2. Jouer une carte fait passer au blanc son tour suivant.'
 if group=='directions':
  black='c4 a6 h2 b8';white='f5 h8 g1 a3';slide='c2c4';old='b7 c7 d7 g2 f1 h1'
  caption='c2 → c4. '+('Les disques c4 et f5' if idx in [64,65] else 'Le blanc f5')+' · '+('axes seuls.' if idx in [62,64] else 'diagonales seules.' if idx in [63,65] else 'deux cases au maximum.')
 if group=='abnegation':
  num={67:2,68:3,69:5}[idx]
  old='a3 a4 a5 h6 h7 g7 b7 c7 c6';black='b4 g4 a6 f1';white='d7 h2 e8 b1'
  close=' '.join('c3 c5 c4 b3 b5'.split()[:num]);available='f3 f5 f4 g3 g5'.split()
  rise=' '.join(available[:num]);old+=' '+' '.join(available[num:])
  caption=f'Le noir b4 cède {close}. Le noir g4 récupère {rise}.'+(' Les cinq libertés sont cédées.' if idx==69 else '')
 if group=='roi':
  old='d4 e4 f4 d6 e6 f6' if idx<80 else 'd6 e6 f6'
  caption='b2 → d2. Le blanc couronné en e5 garde '+('deux libertés en d5 et f5.' if idx<80 else 'cinq libertés en d4 e4 f4 d5 f5.')
  black='d2 b6 h3 a4';white='e5 h7 g2 c8';old+=' b7 c7 c6 h1 g1 f2'
 if group=='zone':
  caption=('d4 et e4 sont interdites' if idx<84 else 'c4 d4 e4 sont interdites')+' au blanc d6. Noir joue b2 → e2.'
  black='e2 a4 g7 a7';white='d6 b5 f5 h1';old='b6 b7 c7 g1 g2 h3 f6 g6'
 if group=='fraternite':
  num=idx-84
  black=' '.join('c3 d4 e4 f3'.split()[:num]+['a7','h7'][num-2:])
  white='b5 g5 a2 g1';old='b1 b2 c2 b6 c6 g6 f7 g7'
  caption='Groupe de '+str(num)+' noirs en '+' '.join(black.split()[:num])+'. Les liens dorés marquent les contacts.'
 if group=='cadrans':
  black='d2 b6 c3 f7';white='g7 g3 f6 b3';old='b1 c1 h4 f3 f2 g1 c7 c6 d7'
  caption='b2 → d2. Nord-ouest et sud-est inactifs pour '+('les deux camps. Les disques b6 et g3 sont marqués.' if idx<91 else 'les blancs seuls. Seul g3 est marqué entre b6 et g3.')
 if idx in DURATIONS:caption+=f' Arc de {DURATIONS[idx]} segment(s).'
 return fam,caption,black,white,old,close,rise,slide,reserve

def other(key):
 k,idx=VAR.get(key,(key,0))
 global accent,core
 fam,caption,black,white,old,close,rise,slide,reserve=variant(k,idx,NEW[key])
 setup(1)
 cam=sc.camera
 R=cam.rotation_euler.to_matrix();u,v,n=(R@x for x in [X,Y,Z])
 ink,shine={'blocage':('9822ff','efaeff'),'trous':('ff4805','ffdf65'),'pieces':('00db80','bdffe4'),'duree':('286eff','aceeff'),'objectifs':('ffbc26','fffeba'),'temps':('ff8802','ffdd48'),'contres':('f90929','ff9356')}[fam]
 accent=mat('Flamme',ink,.14,.23,2.4);core=mat('Cœur',shine,.12,.19,3)
 glass=mat('Laque',ink,.46,.21,.23)
 A=black.split();B=white.split();H=old.split() if old!='*' else [x+y for x in 'abcdefgh' for y in '12345678' if x+y not in A+B]
 C=close.split();D=rise.split()
 if slide and slide[:2] not in H+B+C:H.append(slide[:2])
 layout(k,A,B,H,C,D,slide,reserve)
 sc['caption']=caption
 sc['closed']=' '.join(C);sc['opened']=' '.join(D)
 board(0,(A,B,H+C+D))
 def pos(t,z=.07):return xyz(t,z)
 def wire(p,coords,w=.09,m=None,loop=False):
  line([p+u*x+v*y for x,y in coords],m or accent,w,loop)
 def jewel(p,r,m=None):
  b.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=r,location=p);finish(b.context.object,m or gold)
 def face(p,r,m,h=.13):
  o=cyl(p,r,h,m,.035);o.rotation_euler=cam.rotation_euler
 def badge(p,r,m):
  face(p,r,gold,.17);face(p+n*.1,r*.88,m);hoop(p+n*.18,r*.79,n,core,.024)
 def arrow(pts,w=.1,m=None):
  line(pts[:-4],m or accent,w)
  tip(pts[-1],pts[-1]-pts[-6],w*5.6,m or accent,n)
 def stroke(p,r,a,b,m=None,w=.1):
  arrow([p+r*(u*cos(t)+v*sin(t)) for t in (a+(b-a)*j/60 for j in range(61))],w,m)
 def pole(p,q,w=.06,m=None):
  line([p,q],m or gold,w)
 def beam2(p,q,w=.09,m=None):
  line([p,q],m or accent,w);tip(q,q-p,w*5,m or accent,n)
 def blast(p,num=10,r=1.5):
  for j in range(num):
   t=2*pi*j/num;d=u*cos(t)+v*sin(t);tapered([p+d*r*random.uniform(.58,1.3),p+d*.27,p],accent if j%2 else core,.085)
  spark(p,25,r*.76)
 def gate(p,w,h,m=gold):
  line([p+X*cos(t)*w+Z*sin(t)*h for t in (pi*j/48 for j in range(49))],m,.105)
 for s in C:
  if k in ['rempart','belier-brisant','abnegation']:
   p=pos(s,.012)
   sq(p,.49,accent,.043)
   for j in range(3):
    off=V((-.26+j*.26,.32,-.17-random.uniform(0,.15)))
    shard(p+off,.105,tiles[j%2])
   continue
  p=pos(s,.02);launch(p,16);sq(p,.49,accent,.064)
  for j in range(4):
   d=V((cos(pi*j/2),sin(pi*j/2),0));w=Z.cross(d)
   f=p+d*.43;pts=[f+w*.41,f-w*.41,p+d*.13+w*.07-Z*random.uniform(.24,.48)]
   mesh(pts+[q-Z*.085 for q in pts],[(0,1,2),(3,4,5),(0,3,4,1),(1,4,5,2),(2,5,3,0)],tiles[(ord(s[0])+int(s[1]))%2],.013)
  scatter(p,6 if k=='rempart' else 16,.63,.36 if k=='rempart' else .66,[accent,gold,tiles[0]]);light(p+Z*.56,5 if k=='rempart' else 19,.38,ink)
 for s in D:
  if k in ['explosion','percee','abnegation']:
   p=pos(s,.235)
   cube(p-Z*.11,(.93,.93,.22),tiles[(ord(s[0])+int(s[1]))%2],.035)
   sq(p,.452,accent,.024)
   sq(p-Z*.21,.48,glass,.037)
   for j in [-1,1]:
    h=p+j*.39*X-Y*.46;pole(h-Z*.32,h,.037,core)
   wire(p-Y*.48,[(-.16,.025),(0,.19),(.16,.025)],.041,accent)
   continue
  p=pos(s,.31);cube(p-Z*.085,(.94,.94,.18),tiles[(ord(s[0])+int(s[1]))%2],.044);sq(p,.45,core,.036);sq(p-Z*.24,.49,accent,.043)
  for i in [-1,1]:
   for j in [-1,1]:
    q=p+.4*(i*X+j*Y);pole(q-Z*.72,q,.052,accent)
   q=p+.5*i*X-Y*.53;beam2(q-Z*.31,q+Z*.45,.061)
  light(p+Z*.23,10,.2,ink)
 if slide:
  p=pos(slide[:2]);q=pos(slide[2:])
  if k.startswith('belier'):random.seed(1341)
  if k not in ('aspiration','rempart'):launch(p);sq(p,.48,accent,.039)
  else:p+=Z*.28
  d=(q-p).normalized()
  if k not in ('percee','rempart'):beam(p,q-d*.42,.116)
  ring(q,.53,accent,.043)
  if k!='percee':ring(q,.45,core,.019);light(q+Z*.43,5,.35,ink)
 O=V((0,0,.06));P=pos('d4');Q=pos('e4')
 F=pos(C[0]) if C else P;G=pos(D[0],.36) if D else Q
 T=O+Z*2.85
 if k=='sillage':
  for j in (-1,1):
   tapered([pos('b4')+j*Y*1.52,pos('d4',.16)+j*Y*.75,q],accent,.14,.33)
   spark(F+j*Y*.86)
 elif k=='flanc':
  line([q+Z*.24,q+Z*1.36,F+Z*1.36,F+Z*.8],gold,.11)
  beam2(F+Z*1.36,F,.12);jewel(q+Z*1.36,.2)
 elif k=='eclipse':
  h=F+Z*1.75;face(h,1.16,accent);face(h+.06*u+.17*n,1.05,abyss,.25)
  hoop(h,1.24,n,core,.043);pole(F,h,.09,accent);line(arc(q,F,.43),glass,.041)
 elif k=='entrave':
  for j in (-1,1):
   a=P+j*X;wire(a,[(-j*.08,0),(j*.54,1.04),(j*.07,2.1)],.19,gold)
   wire(a,[(0,0),(j*.38,1.04),(0,2.1)],.083);spark(a)
 elif k=='cloison':
  for j in (-1,1):
   p=O+j*Y*.49-Y*.5
   for x in [-1,1]:pole(p+X*x,p+X*x+Z*1.3,.062)
   for i in range(3):pole(p-X+Z*i*.44,p+X+Z*i*.44,.054,accent)
 elif k=='empreinte':
  for i in range(3):ring(F+Z*(.27+i*.42),.55+i*.06,accent,.067)
  cyl(F+1.65*Z,.72,.32,gold);cyl(F+1.48*Z,.58,.09,glass);jewel(F+2.17*Z,.46,dark)
 elif k=='tempo':
  h=F+Z*3.86;pole(h,F+Z*.8,.097);jewel(h,.23);jewel(F+Z*.8,.63,glass)
  hoop(F+Z*.8,.63,n,gold,.068);stroke(h,3.04,-2.39,-1.69);stroke(h,3.04,-.74,-1.43)
 elif k=='impact':
  for j in range(4):
   p=F+Z*1.49+(j-1.5)*u*.5
   cube(p,(.48,.93,1.03),base,.15);cube(p-Z*.46,(.46,.86,.22),gold,.068)
  cube(F+Z*2.25,(1.93,1.04,.62),dark,.1);cube(F+Z*2.64,(1.83,.98,.18),gold,.06)
  cube(F+Z*1.72+n*.5+u*.44,(1.12,.52,.52),base,.14)
  blast(F+.46*Z)
 elif k=='nasse':
  for j in range(14):
   for i in [-1,1]:
    line([Q+1.56*(1-t*.93)*(X*cos(j*pi/7+t*i*1.56)+Y*sin(j*pi/7+t*i*1.56))+Z*2.49*t for t in (a/20 for a in range(21))],gold if i==1 else glass,.035)
  jewel(Q+Z*2.56,.23);ring(Q,1.55,accent,.087)
 elif k=='eclat':
  h=F+Z*1.65;blast(h,14,1.93);jewel(h,.43,core);beam2(h,F,.13)
 elif k=='source':
  for i in range(8):
   d=X*cos(i*pi/4)+Y*sin(i*pi/4)
   tapered(arc(G+d*1.21,G,1.31+i%2*.52),accent,.082)
   jewel(G+d*.65+Z*(1.31+i%2*.52),.104,core)
  spark(G+Z*1.66,35,.95)
 elif k=='ecluse':
  for a,j in [(F,-1),(G,1)]:
   for s in [1,-1]:pole(a+Y*.64*s,a+Y*.64*s+Z*2.19,.079)
   for i in range(4):cube(a+.26*j*X+Z*(.25+i*.27+.47*(1+j)),(.18,1.29,.24),amber,.03)
   beam2(a-.65*j*X+Z*(1.24-j*.85),a-.65*j*X+Z*(1.24+j*.85),.106)
 elif k=='glissement':
  path=arc(G,F,2.58);arrow(path,.13)
  for j in [17,38,57]:
   p=path[j]+Z*.34;cube(p,(.89,.89,.24),dark,.045);sq(p+Z*.13,.43,gold,.052)
 elif k in ['pont','galerie']:
  if k=='pont':
   for j in [-1,1]:
    c=(P+Q)/2+Y*.58*j
    gate(c,1.85,1.33);gate(c+Z*.19,1.85,1.33,accent)
    for i in range(-3,4):
     p=c+X*i*.41;pole(p,p+Z*(1.33*math.sqrt(1-(i*.41/1.85)**2)),.037)
  else:
   for s in D:
    p=pos(s);line([p+Y*cos(t)*.69+Z*sin(t)*1.78 for t in [pi*i/36 for i in range(37)]],gold,.136)
    line([p+Y*cos(t)*.58+Z*sin(t)*1.61 for t in [pi*i/36 for i in range(37)]],accent,.053)
   for j in [-1,1]:pole(Q+Y*.57*j,Q+X+Y*.57*j,.078)
 elif k=='passerelle':
  for j in (-1,1):
   h=G-X*.54+Y*.61*j;pole(h-Z*.3,h+Z*1.68,.083);pole(h+Z*1.68,h+X*1.17,.04,accent);jewel(h+Z*1.68,.125)
  for i in range(5):cube(G+X*(i*.21-.45)+Z*.09,(.18,1.03,.12),gold,.03)
 elif k=='decalage':
  h=q+Z*1.73;stroke(h,1.44,.15,pi-.22);stroke(h,1.44,pi+.17,2*pi-.22,gold);jewel(h,.28)
 elif k=='ouverture':
  for j in [-1,1]:
   h=G+X*.71*j+Z*.93
   cube(h,(.49,.18,2.02),gold,.041);cube(h-Y*.11,(.38,.05,1.83),glass)
   beam2(h+Z*1.34,h+X*j+Z*1.34,.087)
 elif k=='sablier':
  for i in [0,1]:
   h=G+Z*(.33+i*2.58);cyl(h,.96,.16,gold)
   b.ops.mesh.primitive_cone_add(vertices=48,radius1=.72 if not i else .073,radius2=.073 if not i else .72,depth=1.27,location=h+Z*(.64-i*1.28));finish(b.context.object,glass,.04,True)
   ring(h+Z*(.23-.46*i),.64,core,.055)
  for i in [-1,1]:pole(G+u*i*.84+Z*.32,G+u*i*.84+Z*2.97,.07)
  jewel(G+Z*1.63,.18,core)
 elif k=='puits':
  for j in [-1,1]:
   h=G+X*j*.99;pole(h-Z*.23,h+Z*2.39,.12,amber);pole(G+X*.39*j,G+X*.39*j+Z*2.32,.044,accent)
  pole(G-X*1.29+Z*2.43,G+X*1.29+Z*2.43,.23)
  for i in range(-4,5):hoop(G+Z*2.43+X*.12*i,.26,X,glass,.058)
  h=G+X*1.31+Z*2.43;pole(h,h+Y*.7,.079);jewel(h+Y*.7,.18)
 elif k=='taquin':
  for j in [-1,1]:pole(P-X*.6+Y*.6*j,Q+X*.6+Y*.6*j,.085)
  cube((P+Q)*.5+Z*.84,(.96,.97,.29),amber,.048);beam2(Q+X*.72+Z*1.39,P-X*.72+Z*1.39,.125)
 elif k=='abnegation':
  h=T-Z*.65;pole(h,h-Z*2.1,.09);jewel(h,.31);pole(h-X*1.69-Z*.47,h+X*1.69+Z*.47,.106)
  for j in [-1,1]:
   p=h+j*(X*1.69+Z*.47)
   for i in [-1,1]:pole(p,p+X*.76*i-Z*.97,.044)
   cyl(p-Z,.8,.09,gold);ring(p-Z*.91,.72,accent,.06)
   for s in (C if j<0 else D):pole(pos(s,.39),p-Z,.034,accent)
   for l in range(len(C)):
    jewel(p-Z*.78+u*(l-(len(C)-1)*.5)*.37,.158,core if j>0 else glass)


 def ice(s):
  p=pos(s);ring(p,.58,accent,.072)
  for j in range(7):
   d=V((cos(j*2*pi/7),sin(j*2*pi/7),0))
   h=.54+.99*(.5+.5*d.y)
   b.ops.mesh.primitive_cone_add(vertices=5,radius1=.239,radius2=.016,depth=h,location=p+.56*d+Z*h*.5)
   o=finish(b.context.object,mat('Cristal','71cdff',.34,.19,.53) if j%2 else mat('Glace','367bf5',.41,.2,.4))
   o.rotation_euler=(Z+.25*d).to_track_quat('Z','Y').to_euler()
 def card(p,theta,m):
  rot=R@Euler((0,radians(theta),-.18)).to_matrix()
  for z,w,h,d,m0 in [(0,2.1,2.98,.14,gold),(.09,1.94,2.82,.07,m),(.14,1.72,2.61,.045,amber),(.18,1.63,2.53,.042,m)]:
   cube(p+rot@V((0,0,z)),(w,h,d),m0,.045).rotation_euler=rot.to_euler()
  for i in [-1,1]:
   for j in [-1,1]:jewel(p+rot@V((i*.68,j*1.11,.22)),.087,gold)
  for i in range(8):
   for j in range(8):cube(p+rot@V(((i-3.5)*.164,(j-3.5)*.164,.22)),(.162,.162,.04),gold if (i+j)%2 else dark).rotation_euler=rot.to_euler()
 if fam=='duree':
  count=DURATIONS[idx]
  h=v*4.22+n*2.85
  # Chaque élément visible est une seule courbe, séparée de ses voisines.
  spread=min(.37,1.58/count)
  for i in range(count):
   a=(i-(count-1)*.5)*spread
   pts=[h+u*4.49*sin(t)+v*4.49*(cos(t)-1) for t in (a+(spread-.084)*(j/24-.5) for j in range(25))]
   o=line(pts,accent,.165);o.name='Durée.'+str(i+1);o['tour']=i+1
 if k=='permutation':
  h=(P+Q)/2+.44*Z
  for j in [-1,1]:
   arrow([h+j*(1.45*X*cos(t)+Y*sin(t))+.33*Z*sin(t) for t in [i*pi/40 for i in range(41)]],.128,accent if j==1 else gold)
 elif k=='refoulement':
  for i in range(3):wire(Q+Z*.67+X*(i*.52-.55),[(-.41,.65),(.08,0),(-.41,-.65)],.115,gold if i==0 else accent)
  pole(P+Z*.43,Q+Z*.43,.08);spark(Q)
 elif k=='aspiration':
  h=pos('b4')
  line([h+t*X+Z*.59+(1.23-t)*(Y*cos(t*6*pi)+Z*sin(t*6*pi)*.67) for t in (i/145 for i in range(146))],accent,.069)
  beam2(h-X+Z*.58,pos('c4',.51),.112,gold)
 elif k=='choc':
  h=pos('e3',.48);blast(h,12,1.31);arrow(arc(h,pos('f4',.44),1.24),.108)
 elif k=='sommation':
  h=pos('d5');ring(h,.83,gold,.086)
  for j in range(4):
   d=V((sin(j*pi/2),cos(j*pi/2),0));beam(h+d*1.83,h+d*.62,.121)
  for j in range(3):wire(h+Z*(1.3+.64*j),[(-.78,.53),(0,0),(.78,.53)],.103,accent if j else gold)
 elif k=='echange':
  beam(pos('g3',.4),pos('c3',.39),.139,gold);ring(pos('c3'),.52,gold,.064)
  for i in [-1,1]:stroke(T-Z*.84,1.19,i*pi/2,i*pi/2+2.68,accent if i==1 else gold,.13)
 elif k=='givre':
  for s in B:ice(s)
 elif k=='bouclier':
  r=1.5 if idx==22 else 2.5
  sq(P,r,gold,.091);sq(P,r-.09,accent,.04)
  for j in range(8):
   d=V((cos(j*pi/8),sin(j*pi/8),0))
   width=r/max(abs(d.x),abs(d.y))
   line([P+d*width*cos(t)+Z*r*1.12*sin(t) for t in [pi*i/44 for i in range(45)]],accent,.053)
  jewel(P+r*1.12*Z,.19)
  for i in [-1,1]:
   for j in [-1,1]:jewel(P+r*(i*X+j*Y),.12)
 elif k=='embargo':
  h=Q+Z*2.63;card(h,10,dark);h+=n*.63
  if idx==58:
   hoop(h,1.22,n,accent,.165);wire(h,[(-.86,-.86),(.86,.86)],.17)
  elif idx==59:
   badge(h,1.16,base)
   for i in [-1,1]:wire(h+n*.25,[(i*.34,.57),(i*.34,-.57)],.194,core)
   stroke(h,1.46,pi*1.23,-.52,accent,.125)
  else:
   for j in [-1,1]:
    p0=h+u*j*.85+v*j*.26;badge(p0,.78,amber);wire(p0+n*.24,[(-.41,0),(.41,0)],.124,core)
    beam2(p0-v*.83,p0-v*1.72,.091)
 elif k=='directions':
  for s in (['c4','f5'] if idx in [64,65] else ['f5']):
   h=pos(s,.14);ring(h,.51,core,.054)
   for i in range(8):
    d=V((cos(i*pi/4),sin(i*pi/4),0));w=Z.cross(d)
    if idx==66 or i%2==(idx%2):
     r=(2 if idx==66 else 1.65 if idx>=64 else 2.04)*(1.36 if i%2 else 1)
     a=h+d*.5;l=h+d*r
     pole(a,l-d*.31,.094,accent);tip(l,d,.52,core)
     if idx==66:pole(l-w*.25,l+w*.25,.086,gold)
    else:
     a=h+1.23*d
     pole(h+d*.55,a,.041,base)
     for j in [-1,1]:pole(a-.21*d+.21*j*w,a+.21*d-.21*j*w,.078,gold)
 elif k=='roi':
  h=pos('e5',1.23);ring(h,1.02,gold,.136);ring(h+.24*Z,1.04,accent,.1)
  for i in range(8):
   a=pi*i/4;d=V((cos(a),sin(a),0));w=Z.cross(d)
   pt=h+d*1.27+Z*(1.1+.44*(i%2));tri=[h+d-w*.46,h+d+w*.46,pt]
   mesh(tri+ [p-d*.12 for p in tri],[(0,1,2),(3,4,5),(0,3,4,1),(1,4,5,2),(2,5,3,0)],gold,.025);jewel(pt,.128,glass)
  ring(pos('e5'),.62,accent,.07)
  for s in ('d5 f5' if idx<80 else 'd5 f5 d4 e4 f4').split():sq(pos(s),.413,accent,.067)
 elif k=='zone':
  for s in ('d4 e4' if idx<84 else 'c4 d4 e4').split():
   p0=pos(s);sq(p0,.45,accent,.067)
   for i in [-1,1]:pole(p0-.33*X+.33*i*Y,p0+.33*X-.33*i*Y,.10,glass)
   h=p0+.48*Y
   for j in [-1,1]:pole(h+X*j*.46,h+X*j*.46+Z*.81,.05,gold)
   for i in range(4):pole(h-X*.44+X*.22*i+Z*.35,h-X*.22+X*.22*i+Z*.78,.102,accent if i%2 else dark)
 elif k=='cadrans':
  for o in sc.objects:
   if o.name.startswith(('Sable','Noyer')) and o.location.x*o.location.y<0:o.data.materials[0]=base if o.name.startswith('Sable') else dark
  for d in (X,Y):pole(O-d*4,O+d*4,.081,accent)
  for j in [1,-1]:
   sq(O+2*j*(X+Y),1.94,core,.047)
   for i in range(9):
    d=V((cos(pi*i/16),-sin(pi*i/16),0))*j;pole(O+d*3.23,O+d*3.66,.044)
  ring(O,.72,gold,.1)
  for s in (['b6','g3'] if idx<91 else ['g3']):
   h=pos(s,.37);ring(h,.72,accent,.1);pole(h-.54*X-.54*Y,h+.54*X+.54*Y,.117,core)
 elif k=='machine':
  h=T+Z*2.9+u*.36;badge(h,1.43,dark)
  for i in range(12):
   d=u*cos(i*pi/6)+v*sin(i*pi/6);pole(h+d*1.02+n*.2,h+d*1.22+n*.2,.04)
  wire(h+n*.24,[(-.72,.69),(0,0),(.52,.3)],.09,gold);stroke(h,1.86,.52,5.63,accent,.14)
  for j,(x,y) in enumerate([('f4','c4'),('b6','e6'),('e2','b2'),('g5','g2')][:2 if idx==26 else 4]):
   a=pos(x,.15);s=pos(y,.15);d=(s-a).normalized()
   hoop(a,.45,Z,gold,.072)
   hoop(a+Z*.14,.43,Z,accent,.055)
   for i in range(3):pole(a+Z*.04*i-.31*X,a+Z*.04*i+.31*X,.017,core)
   beam(a+d*.42,s-d*.47,.147)
   ring(s,.51,gold,.053)
 elif k=='zugzwang':
  h=T-.41*Z
  for i in [-1,1]:cube(h+u*i*.39,(.43,1.76,.26),gold,.074).rotation_euler=cam.rotation_euler
  arrow(arc(pos('c4',.4),pos('f4',.41),.71),.134);ring(pos('f4'),.54,accent,.08)
 elif k=='attente':
  h=P+Z*1.55
  for i in range(3):
   hoop(h+v*i*.42,.97-.21*i,n,accent,.081,pi*.13,pi*.87)
  for i in range(9):
   t=2*pi*i/9;jewel(P+1.51*(X*cos(t)+Y*sin(t)),.15,core if i==0 else gold)
  ring(P,.61,accent,.071)
 elif k=='alignement':
  for s in A[:3]:ring(pos(s),.59,accent,.085)
  for j in [-1,1]:
   delta=(X-Y)*.43*j;pole(pos('b3')+delta,pos('f7')+delta,.066,core)
 elif k=='geolier':
  h=P+Z*1.47;hoop(h,.79,n,gold,.154);wire(h,[(-.54,-.54),(-1.88,-1.88),(-2.27,-1.49),(-2.01,-1.23),(-1.74,-1.5)],.15,gold);sq(P,.56,accent,.096)
 elif k=='dernier-mot':
  h=pos('d3');pole(h+.39*X,h+.39*X+3.45*Z,.07)
  for i in range(6):
   for j in range(4):
    p=h+X*.39+Z*3.33+u*(.21+i*.37)-v*(j*.37)+n*.28*sin(i)
    cube(p,(.39,.39,.26),dark if (i+j)%2 else gold,.022).rotation_euler=cam.rotation_euler
 elif k=='territoire':
  sq(P,1.52,accent,.087);sq(P,1.63,gold,.046)
  for j in [-1,1]:
   for i in [-1,1]:
    h=P+1.49*(j*X+i*Y);pole(h,h+Z*.79,.058);jewel(h+Z*.83,.17,core)
 elif k=='cibles':
  for s,t in [('c4','c2'),('f5','f7')]:
   h=pos(s)
   for j in range(3):ring(h,.2+.31*j,accent if j!=1 else dark,.087)
   a=h+Z*2.05+X*.78;pole(h,a,.057);tip(h,h-a,.54,core,n);wire(a,[(-.29,.21),(0,0),(.13,.41)],.124,gold)
 elif k=='fraternite':
  for i,s in enumerate(A[:idx-84]):
   h=pos(s);ring(h,.56,accent,.086)
   if i:line(arc(pos(A[i-1],.32),h+Z*.26,.91),gold,.1)
  wire(T,[(-1,0),(-.63,.43),(0,.12),(.63,.43),(1,0),(0,-.96)],.118,accent,True)


 elif k=='reparation':
  for j in [-1,1]:
   h=G+u*.36*j
   wire(h,[(-.22,.04),(-.22,1.14),(.22,1.14),(.22,.04)],.092,gold)
  wire(G+Z*2.35,[(-.71,0),(.71,0)],.193)
  wire(G+Z*2.35,[(0,-.7),(0,.7)],.19)
 elif k=='riposte':
  ice('f5');h=pos('f5',.44);arrow(arc(G,h,2.38),.139);blast(h,8,.91)
 elif k=='contre-terrain':
  h=(F+G)*.5+Z*1.76
  stroke(h,1.52,-.1,2.83,accent,.141);stroke(h,1.52,pi-.1,5.97,gold,.141)
  cube(h,(.86,.86,.86),base,.092).rotation_euler=(.3,.55,.44)
 elif k=='sanction':
  for i in range(4):
   h=T+u*(i-1.5)*1.32-v*.22*(i-1.5)**2
   badge(h,.62,amber);wire(h+n*.21,[(0,.33),(.27,0),(0,-.33),(-.27,0)],.05,core,True)
   line(arc(pos('f4',.43),h-Z*.64,.22),accent,.041)
 elif k=='joker':
  h=T+Z*.46;card(h-u*.91,-32,glass);card(h+u*.91,39,dark)
  stroke(h+n*.99,1.99,3.54,5.94,gold,.117)
  line([h+v*y+n*.87+u*.13*sin(y*4) for y in [i*.08 for i in range(-19,20)]],accent,.088)
 elif k=='rappel':
  path=[F.lerp(pos('c4',.46),t)+Z*2.69*sin(t*pi)+X*1.42*sin(t*pi*2) for t in (i/90 for i in range(91))]
  arrow(path,.158);line([p+n*.16 for p in path[:-5]],core,.035);ring(pos('c4'),.54,accent,.087)
 elif k=='macon':
  h=G+Z*1.13
  tri=[h-u*.29-v*.38,h+u*1.89+v*.49,h+u*.75+v*1.48]
  mesh(tri+[p-n*.17 for p in tri],[(0,1,2),(3,4,5),(0,3,4,1),(1,4,5,2),(2,5,3,0)],steel,.041)
  line(tri,gold,.058,True);wire(h+n*.11,[(.81,.59),(1.2,1.25),(1.81,1.84)],.102,gold)
  wire(h+n*.11,[(1.55,1.59),(2.65,2.64)],.194,glass);jewel(h+n*.11+u*2.65+v*2.64,.211)
 elif k=='eboulement':
  for i in range(37):
   t=random.uniform(.07,1);p=F.lerp(Q,random.random())+t*Z*3.13+V((random.uniform(-1,1)*t,random.uniform(-.67,.67),0))
   z=random.uniform(.13,.56)*(.56+t*.57);cube(p,(z,z,z),random.choice([tiles[1],tiles[0],base,glass]),.029).rotation_euler=[random.random()*3 for _ in range(3)]
   if i%4==0:pole(p,p+Z*.76,.032,accent)
  blast((P+Q)/2+.43*Z,11,1.13)
 elif k=='ancrage':
  h=P+Z*2.23;hoop(h+v*1.32,.414,n,gold,.137)
  wire(h,[(0,.96),(0,-1.17)],.177,gold);wire(h,[(-.88,.54),(.88,.54)],.128,gold)
  for j in [-1,1]:
   pts=[h+u*1.33*sin(i*.029)*j-v*1.18*cos(i*.029) for i in range(53)]
   arrow(pts,.161,gold);line([p+n*.168 for p in pts[:-8]],accent,.037)
  beam(pos('f4'),P+X*.54,.117)
 elif k=='liberation':
  h=P+Z*1.84
  for j in [-1,1]:
   for i in range(3):
    p=h+j*u*(1.17+i*1.02)-v*i*i*.24
    pts=[p+u*j*.72*cos(t)+v*(.34*sin(t)-i*.23*cos(t))+n*(.27*sin(t) if i==1 else 0) for t in (l*pi/42 for l in range(85) if i or abs(l-42)>9)]
    if not i:pts=pts[len(pts)//2:]+pts[:len(pts)//2]
    line(pts,steel if i==1 else gold,.13)
  blast(h,10,1.04)
 elif k=='sabotage':
  h=Q+Z*2.83
  for i in [-1,1]:
   a=h+u*.23*i+v*.16*i;angle=0 if i>0 else pi
   hoop(a,1.05,n,gold,.26,angle-1.43,angle+1.43)
   for j in range(-2,3):
    t=j*.57+angle
    cube(a+1.36*(u*cos(t)+v*sin(t)),(.52,.38,.38),amber,.061).rotation_euler=(R@Euler((0,0,t)).to_matrix()).to_euler()
  wire(h+n*.41,[(.22,1.69),(-.24,.39),(.25,.07),(-.19,-1.58)],.098);spark(h,32,1.17)

 elif k=='rempart':
  for j in [-1,1]:pole(pos('c2')-X*.49+Y*.53*j,pos('e2')+X*.5+Y*.53*j,.038,accent)
  # Flèche biseautée, lisible au-dessus du bord arrière des trois puits.
  start=pos('c2',1.04)-X*.23
  end=pos('f2',.51)-X*.33
  tangent=end-start
  along=(tangent-n*tangent.dot(n)).normalized()
  side=n.cross(along)
  for depth,margin,m in [(0,.089,dark),(.058,.046,accent),(.115,0,core)]:
   a=start+n*depth;b0=end+n*depth+along*margin
   neck=b0-along*(.64+margin);w=.109+margin
   points=[a-side*w,neck-side*w,neck-side*(.356+margin),b0,neck+side*(.356+margin),neck+side*w,a+side*w]
   obj=mesh(points,[tuple(range(7))],m)
   obj.modifiers.new('Relief','SOLIDIFY').thickness=.032
   obj.name='Flèche Rempart '+m.name
  pole(pos('c2',.12),start,.037,accent)
  jewel(start,.126,core)
  ring(pos('d1'),.49,gold,.045)
 elif k.startswith('belier'):
  h=pos('d4',.36)
  for i in [0,1]:
   hoop(h+X*(.09*i-.66),.6+.21*i,X,core if i==0 else accent,.07)
  for j in range(-2,3):
   tapered([h+Y*.22*j+X*.57,h+Y*.19*j+X*1.55,pos('g4',.18)+Y*j*.15-X*.76],accent if j%2 else core,.059)
  tip(pos('g4',.23)-X*.48,X,.54,accent);ring(pos('g4'),.5,dark,.082);ring(pos('g4'),.61,accent,.04)
 elif k=='percee':
  for i in [-1,1]:pole(pos('d3',.28)+X*.52*i-Y*.55,pos('d5',.28)+X*.52*i+Y*.55,.033,gold)
  beam(pos('d2',.31),pos('d6',.32)+Y*.22,.071,glass)
  ring(pos('d7',.023),.456,dark,.038)
 elif k=='explosion':
  for r in [1.32,1.46]:ring(P+Z*.34,r,accent,.042 if r>1.4 else .022)
  for j in range(8):
   d=V((cos(j*pi/4),sin(j*pi/4),0));tip(P+Z*.36+d*1.25,d,.32,gold)
  beam(P+Z*.32+X*1.49,pos('g4',.36),.065,gold)

def compose(key):
 cam=sc.camera
 az=cam.rotation_euler.z
 width=8*(abs(cos(az))+abs(sin(az)))
 extra=key.startswith('blindage') or key=='annulation'
 factor=.95
 cam.data.ortho_scale=width*1.5/factor
 cy={'forage':-1.6,'levitation':-.88,'cavalier':-.50,'saut-libre':1.49,'meteores':1.48,'teleportation':.05,'ricochet':.03}.get(key,1.56 if extra else -.56)
 if key.startswith('ricochet'):cy=.03
 if key in NEW:cy=HEIGHT.get(key,-.48)
 cam.data.shift_y=cy/cam.data.ortho_scale
 sc['illustration']=key
 sc['board_width']=factor
 sc.render.filepath='//../originaux/'+key+'.png'
 assert sc['black']==sc['white']==4,key
 assert not any(o.type=='FONT' for o in sc.objects)
 if pct==100:b.ops.wm.save_as_mainfile(filepath=os.path.join(root,'scenes',key+'.blend'),compress=True)
 sc.render.filepath=os.path.join(root,'originaux' if pct==100 else 'test',key+'.png')
 b.ops.render.render(write_still=True)
MOVES['ricochet-21']=('a5','f2',*MOVES['ricochet'][2:])
names.append('ricochet-21')
names.extend(NEW)
names.extend('blindage-'+k for k in EMBLEMS)
import json

todo=args[1:] or names
for arg in todo:
 key=names[int(arg)] if arg.isdigit() else arg
 if key in MOVES:setup(1);move_scene(key)
 elif key in NEW:other(key)
 elif key.startswith('blindage-'):setup(3);board(3);shield(key[9:])
 else:
  idx=names.index(key)
  setup(min(idx,3));board(min(idx,3));[cage,saut,meteors,shield,counter][idx]()
 compose(key)



