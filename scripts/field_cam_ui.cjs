const {chromium}=require(process.env.USERPROFILE+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
const b=await chromium.launch({channel:'chrome',headless:true});
try {
 const p=await b.newPage({viewport:{width:1650,height:1150}});
 p.setDefaultTimeout(18000);
 const choose=async (label,value)=>{
   const box=p.locator('[data-testid="stSelectbox"]').filter({hasText:label});
   await box.getByRole('combobox').click();
   await p.getByRole('option').filter({hasText:value}).first().click();
 };
 const wait=async (match,count=1)=>{
   await p.getByText(match).nth(count-1).waitFor();
   console.log(match,await p.getByText(match).allTextContents());
 };
 await p.goto('http://127.0.0.1:8501');
 await wait(/Grad-CAM · .*features\.18\.0 · 7 × 7 native/);
 await choose('Explanation method','LayerCAM');
 await choose('Target layer','features.14.conv.0.0');
 await wait(/LayerCAM · .*14 × 14 native/);
 await p.getByText('Show native grid').first().click();
 await wait(/Native grid · 14/);
 await p.getByText('Visual explanation').first().evaluate(e=>e.scrollIntoView());
 await p.screenshot({path:'outputs/v2/stage6_1/leaf.png'});
 await p.getByText('Compare models',{exact:true}).first().click();
 await wait(/Models (agree|disagree)/);
 await choose('Explanation method','HiResCAM');
 await choose('Target layer','features.7.conv.0.0');
 await wait(/HiResCAM · .*28 × 28 native/,2);
 await choose('Explain class','Early blight');
 await wait(/HiResCAM · Early blight .*28 × 28 native/,2);
 await p.getByText('Visual explanation').first().evaluate(e=>e.scrollIntoView());
 await p.screenshot({path:'outputs/v2/stage6_1/compare.png'});
 if(await p.locator('[data-testid=stException]').count())throw Error('Streamlit error');
 console.log('passed');
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
