Vue.createApp({
data:()=>({nav:['全景总览','数据管理','模型验证','结果与复核','评测分析','历史追溯'],modes:{D03:'铸件外观',D04:'水泵声音',F:'融合判定',D01:'PCB 缺陷',D02:'螺丝异常',M:'尺寸估测'},page:0,state:{events:[],cases:[],reports:{},models:[]},query:'',search:'',limit:25,filter:'D03',busy:false,err:'',current:null,review:{operator:'',note:'',verdict:'NG'},form:{product:'P-001',batch:'B-01',mode:'D03',version:'plus',image:'',audio:'',cases:[],mm:.1,target:50,tol:.1,conf:.25}}),
computed:{
p95(){let a=this.state.events.map(r=>r.ms).sort((a,b)=>a-b);return a[Math.floor((a.length-1)*.95)]||0},stats(){let a=this.state.events;return {'可用测试样本':this.state.cases.length,'近期检测':a.length,'模型判 NG':a.filter(r=>r.quality_level==='NG').length,'待人工复核':a.filter(r=>r.review_required&&!r.reviews).length}},
filtered(){return this.list(this.filter).filter(c=>c.case_id.includes(this.query)||c.path.includes(this.query))},
branches(){return this.form.mode==='F'?['D03','D04']:[this.form.mode]}},
methods:{
fmt(x){return x==null?'—':(x*100).toFixed(2)+'%'},
list(k){return this.state.cases.filter(c=>c.dataset_id===k)},
go(i){this.page=i;this.err='';if(i===2)this.select(this.form.mode);if(i===3&&!this.current)this.current=this.state.events[0];this.refresh()},
url(f){return '/file/'+this.current.inspection_id+'/'+f},
async api(url,d){let r=await fetch(url,d?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)}:{});let v=await r.json();if(!r.ok)throw Error(typeof v.detail==='string'?v.detail:'请检查输入参数、复核人和意见');return v},
async refresh(){try{this.state=await this.api('/api/state')}catch(e){this.err=e.message}},
select(k){this.err='';this.current=null;Object.assign(this.form,{mode:k,version:k==='D02'?'aligned':k==='D01'?'long':'plus',image:'',audio:''});this.form.cases=this.branches.map(b=>this.list(b)[0]?.case_id||'')},
use(c){this.select(c.dataset_id);this.form.cases=[c.case_id];this.page=2},
async load(e,k){let f=e.target.files[0],key=k==='D04'?'audio':'image';this.form[key]='';if(!f)return;if(f.size>14e6){this.err='文件过大，请选取 14 MB 以内文件';e.target.value='';return}this.busy=true;let r=new FileReader();r.onload=()=>this.form[key]=r.result.split(',')[1];r.onloadend=()=>this.busy=false;r.readAsDataURL(f)},
async run(batch=false){this.busy=true;this.err='';try{let tasks=batch?this.list(this.form.mode).slice(0,5).map(c=>({...this.form,audio:'',image:'',cases:[c.case_id]})):[this.form];if(!tasks.length)throw Error('测试集未就绪');for(let d of tasks)this.current=await this.api('/api/inspect',d);if(batch)this.page=5;await this.refresh()}catch(e){this.err=e.message}finally{this.busy=false}},
batch(){this.run(true)},
async caption(){this.busy=true;try{this.current=await this.api('/api/describe/'+this.current.inspection_id,{});this.err=''}catch(e){this.err=e.message}finally{this.busy=false}},
async confirmReview(){try{this.current=await this.api('/api/review/'+this.current.inspection_id,this.review);this.review.note='';this.err='';await this.refresh()}catch(e){this.err=e.message}},
printReport(){this.$nextTick(()=>window.print())},
download(d){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.download=(d.inspection_id||'metrics')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
},async mounted(){await this.refresh();if(this.state.device)this.select(this.state.models.includes('cast')?'D03':'M')}
}).mount('#app')





