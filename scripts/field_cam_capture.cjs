// Capture the existing MLflow run without logging new data.
const {chromium}=require(process.env.USERPROFILE+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const p=await browser.newPage({viewport:{width:1850,height:1100}});
  const base="http://127.0.0.1:5000/#/experiments/20/runs";
  for(const [page,path,expected] of [
    ['experiment','?startTime=ALL','1 matching run'],
    ['run','/00d52490c0ba4c618c76314526b12f78','Grad-CAM_7_deletion']]){
   await p.goto(base+path+(path.includes('?')?'&':'?')+'workflowType=machine_learning');
   await p.waitForTimeout(3000);
   const close=p.getByRole('button',{name:'Close',exact:true}).first();
   if(await close.isVisible())await close.click();
   await p.waitForTimeout(1200);
   const body=await p.locator('body').innerText();
   console.log(body.slice(0,520));
   if(!body.includes('PotatoVision-V2-CAM-Comparison')||!body.includes('MobileNetV2-validation-4-methods-3-layers')||!body.includes(expected))throw Error(expected);
   await p.screenshot({path:'docs/v2/tracking/'+page+'.png'});
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
