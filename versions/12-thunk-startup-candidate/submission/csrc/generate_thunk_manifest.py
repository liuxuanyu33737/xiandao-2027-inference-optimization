from pathlib import Path
import json,struct
p=Path(__file__).resolve().parents[1]
def elf(path):
 b=path.read_bytes();assert b[:4]==b'\x7fELF';e=struct.unpack_from('<16sHHIQQQIHHHHHH',b);segments=[];end=0;symbols={}
 for i in range(e[10]):
  kind,flags,off,va,pa,fs,ms,al=struct.unpack_from('<IIQQQQQQ',b,e[5]+i*e[9])
  if kind==1:segments.append((off,va,fs));end=max(end,va+ms)
 sections=[struct.unpack_from('<IIQQQQIIQQ',b,e[6]+i*e[11]) for i in range(e[12])]
 for s in sections:
  if s[1] in (4,9):assert s[5]==0,'Relocations unsupported'
  if s[1]==11:
   ss=sections[s[6]];strings=b[ss[4]:ss[4]+ss[5]]
   for j in range(s[5]//24):
    n,info,other,idx,val,size=struct.unpack_from('<IBBHQQ',b,s[4]+j*24);name=strings[n:strings.index(b'\0',n)].decode();symbols[name]=val
 def descriptor(name):
  val=symbols[name]
  for off,va,fs in segments:
   if va<=val<va+fs:group,private=struct.unpack_from('<II',b,off+val-va);assert private==0;return val,group
  raise AssertionError('Descriptor outside file segments')
 return len(b),segments,end,descriptor
size,segs,end,dsc=elf(p/'lib/model.hsaco');m=json.loads((p/'csrc/native/manifest.json').read_text());assert len(m)==13
s='struct Segment{size_t offset,address,bytes;};\nstatic const Segment kSegments[]={'+','.join('{%d,%d,%d}'%x for x in segs)+'};\n'
s+='static const size_t kFileSize=%d,kImageSize=%d;\n'%(size,end)
s+='static const uint64_t kOffsets[]={'+','.join(str(dsc(k['.symbol'])[0]) for k in m)+'};\n'
s+='static const uint32_t kGroupSizes[]={'+','.join(str(dsc(k['.symbol'])[1]) for k in m)+'};\n'
size,segs,end,dsc=elf(p/'lib/transfer.hsaco');co,cg=dsc('copy16.kd');no,ng=dsc('normalize128.kd')
s+='static const Segment kCopySegments[]={'+','.join('{%d,%d,%d}'%x for x in segs)+'};\n'
s+='static const size_t kCopyFileSize=%d,kCopyImageSize=%d,kCopyOffset=%d;\nstatic const uint32_t kCopyGroup=%d;\n'%(size,end,co,cg)
s+='static const size_t kNormOffset=%d;\nstatic const uint32_t kNormGroup=%d;\n'%(no,ng)
(p/'csrc/native/thunk_manifest.inc').write_text(s)
