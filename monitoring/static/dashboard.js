const $=id=>document.getElementById(id);
const labels={standing:"站立",walking:"走路",sitting:"坐姿",bending:"彎腰",squatting:"蹲姿",lying:"躺姿",UNKNOWN:"未知"};
const pct=x=>typeof x==="number"?(x*100).toFixed(1)+"%":"—";
function draw(rows){const c=$("chart"),g=c.getContext("2d"),w=c.width,h=c.height;g.clearRect(0,0,w,h);const X=i=>40+i*Math.max(1,w-55)/Math.max(1,rows.length-1),Y=v=>h-25-v*(h-40);g.font="12px sans-serif";for(let i=0;i<=4;i++){let y=Y(i/4);g.strokeStyle="#dde4ed";g.beginPath();g.moveTo(40,y);g.lineTo(w-10,y);g.stroke();g.fillStyle="#53677e";g.fillText((i/4).toFixed(2),3,y+4)}g.strokeStyle="#b11b32";g.setLineDash([6,5]);g.beginPath();g.moveTo(40,Y(.3));g.lineTo(w-10,Y(.3));g.stroke();g.setLineDash([]);for(const [key,color] of [["score","#2865b2"],["effective","#09865f"]]){g.strokeStyle=color;g.lineWidth=2;g.beginPath();let prev=false;rows.forEach((r,i)=>{if(typeof r[key]!=="number"){prev=false;return}if(prev)g.lineTo(X(i),Y(r[key]));else g.moveTo(X(i),Y(r[key]));prev=true});g.stroke()}}
async function state(){try{const r=await fetch("/api/state");if(!r.ok)throw Error();const d=await r.json(),s=d.state;
$("online").textContent=s.online?"ONLINE":"OFFLINE";$("online").className="pill "+(s.online?"good":"warn");$("state").textContent=s.display_state||"OFFLINE";$("state").className=s.alarm_active?"bad":s.display_state==="NORMAL"?"good":"warn";$("alarm").textContent=s.alarm_active?"尚未解除的警報":"無鎖定警報";$("warning").hidden=!s.alarm_active&&!s.demo&&!d.error;$("warning").textContent=(s.demo?"【測試模式】 ":"")+(s.alarm_active?"跌倒警報尚未解除，請確認人員安全。":"")+(d.error?" 監控讀取異常":"");$("posture").textContent=s.online?(labels[s.posture]||s.posture||"未知"):"—";$("confidence").textContent=s.online?"信心 "+pct(s.posture_confidence):"AI 離線";$("age").textContent=typeof s.age_sec==="number"?s.age_sec.toFixed(1)+"s":"—";$("session").textContent=s.session||"等待 AI";$("services").textContent=`AI：${s.online?"連線":"離線"} ｜ Arduino：${s.arduino==="SERIAL_WRITE_OK"?"序列寫入正常":"未驗證"} ｜ SQLite：已連線 ｜ LINE：${s.line==="configured"?"已設定":"未啟用"}`;draw(d.history);updateControls(s)}catch(e){$("online").textContent="網頁連線失敗";$("state").textContent="OFFLINE";$("posture").textContent="—";$("warning").hidden=false;$("warning").textContent="無法讀取監控服務，請確認本機警報。";updateControls({})}}
async function history(){try{const [er,sr]=await Promise.all([fetch("/api/events"),fetch("/api/stats")]);const rows=await er.json(),stats=await sr.json();$("total").textContent=stats.total;$("pending").textContent="未解除 "+stats.pending;$("events").replaceChildren();for(const r of rows){const tr=document.createElement("tr");for(const v of [r.detected_at,(r.test?"TEST ":"")+r.event_id.slice(0,8),pct(r.score),labels[r.posture]||r.posture||"—",r.status,r.line_status||"—"]){const td=document.createElement("td");td.textContent=v;tr.append(td)}$("events").append(tr)}$("days").replaceChildren();const max=Math.max(1,...stats.days.map(d=>d.count));for(const d of stats.days){const div=document.createElement("div");div.className="bar";const text=document.createElement("span");text.textContent=d.day+" · "+d.count;const bar=document.createElement("i");bar.style.width=(d.count/max*50)+"%";div.append(text,bar);$("days").append(div)}}catch(e){}}
let currentState={},busy=false,videoSession=null;
function updateControls(s){
 currentState=s;
 $("ack").disabled=busy||!s.online||!s.alarm_active||s.ai_state==="FALL";
 if(s.video_available){
  if(videoSession!==s.session||!$("liveVideo").getAttribute("src")){
   videoSession=s.session;$("liveVideo").src="/video_feed?session="+encodeURIComponent(s.session)+"&t="+Date.now();
  }
  $("liveVideo").hidden=false;$("videoStatus").hidden=true;
 }else{videoSession=null;$("liveVideo").removeAttribute("src");$("liveVideo").hidden=true;$("videoStatus").hidden=false;}
}
$("liveVideo").onerror=()=>{videoSession=null;$("liveVideo").removeAttribute("src");$("liveVideo").hidden=true;$("videoStatus").hidden=false;};
$("fullscreen").onclick=()=>{if($("videoBox").requestFullscreen)$("videoBox").requestFullscreen().catch(()=>{});};
$("ack").onclick=async()=>{
 if(busy||!currentState.online||!currentState.alarm_active)return;
 if(!confirm("請先確認人員安全。確定解除這次警報？"))return;
 const s=currentState;busy=true;updateControls(s);
 try{
  const r=await fetch("/api/ack",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":document.querySelector('meta[name="csrf-token"]').content},body:JSON.stringify({session:s.session,event_id:s.event_id})});
  const d=await r.json();if(!r.ok)throw Error(d.error||"request failed");
  $("ackStatus").textContent="已送出請求，等待 AI 確認…";
  let result="pending";
  for(let i=0;i<30;i++){
   await new Promise(resolve=>setTimeout(resolve,500));
   const q=await fetch("/api/ack/"+d.session+"/"+d.request_id);
   result=(await q.json()).status;if(result!=="pending")break;
  }
  $("ackStatus").textContent=result==="acknowledged"?"AI 已確認解除警報。":("未確認解除："+result+"；請查看 AI 視窗。");
 }catch(e){$("ackStatus").textContent="解除未確認："+e.message;}
 finally{busy=false;await state();}
};
state();history();setInterval(state,500);setInterval(history,2000);
