from pathlib import Path
import runpy
p=Path(__file__).resolve().parents[1]
elf=runpy.run_path(str(p/'csrc/generate_thunk_manifest.py'))['elf']
size,segs,end,dsc=elf(p/'lib/head_project.hsaco');offsets=[dsc(n+'.kd') for n in ['project_head','gather_head']]
s='static const Segment kHeadSegments[]={'+','.join('{%d,%d,%d}'%x for x in segs)+'};\n'
s+='static const size_t kHeadFileSize=%d,kHeadImageSize=%d;\n'%(size,end)
s+='static const uint64_t kHeadOffsets[]={'+','.join(str(x[0]) for x in offsets)+'};\n'
s+='static const uint32_t kHeadGroups[]={'+','.join(str(x[1]) for x in offsets)+'};\n'
(p/'csrc/native/head_manifest.inc').write_text(s)
