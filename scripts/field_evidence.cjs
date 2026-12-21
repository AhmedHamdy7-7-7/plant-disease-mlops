const {chromium}=require(process.env.USERPROFILE+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root='outputs/v2/stage6/';
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true});
 try{
 const p=await b.newPage({viewport:{width:1800,height:1080}});
 const wait=ms=>p.waitForTimeout(ms);
 async function snap(n){
 await wait(1500);
 console.log(n,(await p.locator('body').innerText()).slice(0,1350));
 await p.screenshot({path:root+'screenshots/'+n+'.png'});
 }
 const go=async path=>{
 await p.goto('http://127.0.0.1:5000/#/'+path);
 await wait(2400);
 const close=p.getByRole('button',{name:'Close',exact:true}).first();
 if(await close.isVisible())await close.click();
 };
 if(process.argv.includes('--app')){
 p.setDefaultTimeout(28000);
 await p.goto('http://127.0.0.1:8501');
 await p.getByText('Overlay',{exact:true}).first().waitFor();
 await p.getByText('Upload image',{exact:false}).first().click();
 await wait(1800);
 await p.locator('input[type=file]').first().setInputFiles(root+'demo.jpg');
 await wait(4500);
 console.log('file upload',await p.locator('body').innerText());
 await p.keyboard.press('Escape');
 await wait(2200);await snap('upload');
 if(!(await p.locator('body').innerText()).includes('96.35%'))throw Error('validation upload prediction mismatch');
 await p.getByText('Compare models',{exact:true}).first().click();
 await p.getByText(/Models (agree|disagree)/).first().waitFor();
 await snap('comparison');
 await p.getByText('V2 field study',{exact:true}).first().click();
 await p.getByText(/Original field test/).first().waitFor();
 await snap('dashboard');
 if(await p.locator('[data-testid=stException]').count())throw Error('dashboard');
 return;
 }
 for(const [n,url] of Object.entries({parameters:'experiments/12/runs/c12d19486ce5478db82236377c59506a',experiments:'experiments',training:'experiments/12/runs?startTime=ALL&workflowType=machine_learning',final:'experiments/14/runs?startTime=ALL',robustness:'experiments/16/runs?startTime=ALL',calibration:'experiments/15/runs?startTime=ALL',registry:'models/PotatoDiseaseClassifier'})){
 await go(url+(url.includes('/runs')&&!url.includes('?')?'?workflowType=machine_learning':url.includes('?')?'&workflowType=machine_learning':''));
 if(n==='parameters'){
 console.log('params', (await p.locator('body').innerText()).split('Parameters').pop().slice(0,500));
 await p.getByText('batch',{exact:true}).first().evaluate(e=>e.scrollIntoView({block:'center'}),undefined,{timeout:2000}).catch(()=>{});
 await snap(n);
 console.log('links',await p.locator('a').evaluateAll(a=>a.filter(x=>/epoch_|metrics/i.test(x.innerText)).slice(-8).map(x=>[x.innerText,x.href])));
 await p.getByText('Model metrics',{exact:true}).first().click({timeout:5000});
 await wait(2000);
 await p.mouse.move(950,730);
 for(let i=0;i<18;i++){
   const item=p.getByText(/epoch_validation_loss/).last();
   if(await item.count()){await item.evaluate(e=>e.scrollIntoView({block:'center'}));break;}
   await p.mouse.wheel(0,690);await wait(550);
 }
 await wait(1100);
 console.log('visible charts',(await p.locator('body').innerText()).slice(-700));
 await snap('curves');
 }else {
 if(n==='registry')await p.setViewportSize({width:1920,height:1950});
 await snap(n);
 if(n==='registry')await p.setViewportSize({width:1800,height:1080});
 }
 }
 await go('experiments/17/runs/4f81acd2875a44bb8e1964b9e742c58a?workflowType=machine_learning');
 await p.getByText('Artifacts',{exact:true}).first().click({timeout:5000});
 await wait(1700);
 await p.getByText('evidence',{exact:true}).first().click({timeout:3000}).catch(()=>{});
 await snap('xai');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
