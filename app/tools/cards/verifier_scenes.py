import bpy as b,json,math,os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
cards=json.load(open('cartes.json'))
report={}
import sys
from mathutils import Matrix
theta=math.radians(21)
phi=math.radians(40)
eye=30*Vector((math.sin(theta)*math.cos(phi),-math.cos(theta)*math.cos(phi),math.sin(phi)))
standard=Matrix.Translation(eye) @ (-eye).to_track_quat('-Z','Y').to_matrix().to_4x4()
scale=12*(math.cos(theta)+math.sin(theta))/.95
duration={19:1,22:1,23:1,57:4,58:4,59:4,60:2,61:6}
for start,values in [(62,[3,3,4,4,3]),(78,[3,5,3,5]),(82,[3,5,3,5]),(89,[3,5,3,5])]:
 duration.update(dict(enumerate(values,start)))
partial='--partial' in sys.argv
shifts={}

for key in sorted({v['illustration'] for v in cards.values()}):
 if partial and not os.path.exists('originaux/'+key+'.png'):continue
 b.ops.wm.open_mainfile(filepath=os.path.abspath('scenes/'+key+'.blend'),load_ui=False)
 sc=b.context.scene
 elevation=90-math.degrees(sc.camera.rotation_euler.x)
 assert abs(elevation-40)<.001,(key,elevation)
 assert sc['illustration']==key
 item=report[key]={'elevation':round(elevation,4),'caption':sc.get('caption','')}
 camera=sc.camera;cam=camera.data
 mat=camera.matrix_world
 assert max(abs(standard[i][j]-mat[i][j]) for i in range(4) for j in range(4))<1e-5,(key,list(mat))
 assert cam.type=='ORTHO' and abs(cam.lens-50)<1e-5 and abs(cam.ortho_scale-scale)<1e-5 and abs(cam.shift_x)<1e-6,(key,cam.ortho_scale)
 assert (sc.render.resolution_x,sc.render.resolution_y,sc.render.pixel_aspect_x,sc.render.pixel_aspect_y)==(1024,1536,1,1)
 item.update(azimuth=round(math.degrees(camera.rotation_euler.z),5),matrix=[list(row) for row in mat],lens=cam.lens,scale=cam.ortho_scale,dy=cam.shift_y)
 ids=[c['id'] for c in cards.values() if c['illustration']==key]
 group=next(c.get('famille',key) for c in cards.values() if c['illustration']==key)
 assert abs(cam.shift_y-shifts.setdefault(group,cam.shift_y))<1e-6
 turns=duration.get(ids[0],0)
 arcs=[o for o in sc.objects if o.name.startswith('Durée.')]
 assert len(arcs)==turns and sorted(o['tour'] for o in arcs)==list(range(1,turns+1)),(key,len(arcs),turns)
 for arc in arcs:
  assert arc.type=='CURVE' and not arc.hide_render and arc.data.bevel_depth>.1 and len(arc.data.splines)==1
  assert arc.active_material.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value>1
  for p in arc.data.splines[0].points:
   px=world_to_camera_view(sc,camera,arc.matrix_world@p.co.xyz)
   assert .04<px.x<.96 and .14<px.y<.865,(key,px)
 item.update(segments=turns,wells=sc['wells'].split(),closed=sc.get('closed','').split(),opened=sc.get('opened','').split())
 # Contrôle des dalles physiques sur les bords les plus éloignés de la caméra.
 rear={c+'8' for c in 'abcdefgh'}|{'a'+j for j in '12345678'}
 slabs=set()
 for o in sc.objects:
  if o.type=='MESH' and not o.hide_render and o.name.startswith(('Sable','Noyer')) and abs(o.location.z+.296)<.002:
   slabs.add(chr(97+round(o.location.x+3.5))+str(1+round(o.location.y+3.5)))
 assert rear-slabs==rear.intersection(item['wells']),(key,rear-slabs,item['wells'])
 if key=='rempart':
  arrow=[o for o in sc.objects if o.name.startswith('Flèche Rempart') and not o.hide_render]
  assert len(arrow)==3
  pts=[world_to_camera_view(sc,camera,o.matrix_world@v.co) for o in arrow for v in o.data.vertices]
  assert max(p.x for p in pts)-min(p.x for p in pts)>.22
 for name in ('Obsidienne','Porcelaine'):
  bodies=[o for o in sc.objects if o.type=='MESH' and o.active_material and o.active_material.name==name
          and len(o.data.vertices)==192 and max(v.co.z for v in o.data.vertices)-min(v.co.z for v in o.data.vertices)>.25]
  assert len(bodies)==4,(key,name,len(bodies))
  item[name]=[chr(97+round(o.location.x+3.5))+str(1+round(o.location.y+3.5)) if o.location.z<1 else 'vol' for o in bodies]
 assert not any(o.type=='FONT' for o in sc.objects)
 points=[world_to_camera_view(sc,sc.camera,Vector((x,y,0))) for x in (-4,4) for y in (-4,4)]
 width=max(p.x for p in points)-min(p.x for p in points)
 assert abs(width-.95)<1e-5 and all(.002<p.x<.998 and .109<p.y<.893 for p in points),(key,width,points)
 item['width']=round(width,4)
 assert sc.render.resolution_percentage==100
json.dump(report,open('test/partial.json' if partial else 'mesures-scenes.json','w'),ensure_ascii=False,indent=2)
print(len(report),'scènes contrôlées')



