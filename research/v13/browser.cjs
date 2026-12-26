const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),{pathToFileURL}=require('node:url'),assert=require('node:assert/strict')
const results=path.join(__dirname,'results')
const file=path.resolve(__dirname,'../outputs-v1.3/MolAstria-1.3-Report.html');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome',args:['--disable-gpu']})
 const evidence={}
 try{
  for(const [width,height] of [[1366,950],[390,844]]) {
   const page=await browser.newPage({viewport:{width,height},offline:true,acceptDownloads:true})
   const errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('request',req=>{if(/^https?:/i.test(req.url()))errors.push(req.url())})
   await page.goto(pathToFileURL(file).href)
   await page.waitForSelector('#focus h3')
   assert.equal(await page.locator('#panel option').count(),12)
   assert.equal(await page.locator('table').count(),8)
   assert.equal(await page.locator('.chart svg g').count(),12)
   await page.screenshot({path:path.join(results,'report-'+width+'.png')})
   if(width>1000)await page.locator('.chart svg').screenshot({path:path.join(results,'forest-zh.png')})
   const layout=await page.evaluate(()=>({overflow:document.documentElement.scrollWidth-innerWidth,clipped:[...document.querySelectorAll('.chart svg text')].filter(t=>{const b=t.getBBox();return b.x<0||b.x+b.width>1080||b.y+b.height>685}).map(t=>t.textContent)}))
   assert.deepEqual(layout,{overflow:0,clipped:[]})
   for (let i=0;i<12;i++){await page.selectOption('#panel',String(i));assert.ok((await page.locator('#focus h3').textContent()).startsWith(await page.locator('#panel option').nth(i).textContent()))}
   const dl=page.waitForEvent('download')
   await page.click('#export');const got=await dl
   const exportFile=path.join(__dirname,'cache','report-'+width+'.csv')
   await got.saveAs(exportFile);assert.equal(fs.readFileSync(exportFile,'utf8').split(/\r?\n/).length,13)
   await page.selectOption('#screen-panel','6')
   assert.ok((await page.locator('#screening caption').textContent()).includes('SolCbio3'))
   assert.equal(await page.locator('#screening tbody tr').count(),6)
   const next=page.waitForEvent('download')
   await page.click('#export-screen')
   const aa=await next
   const dataFile=path.join(__dirname,'cache','screen-'+width+'.csv')
   await aa.saveAs(dataFile);assert.equal(fs.readFileSync(dataFile,'utf8').split(/\r?\n/).length,73)
   await page.locator('details').nth(2).locator('summary').click()
   assert.equal(await page.locator('details').nth(2).locator('tbody tr').count(),6)
   assert.deepEqual(errors,[])
   assert.equal(await page.locator('#methods tbody tr').count(),12)
   evidence[width]={...layout,errors,tables:8,rows:12,download:got.suggestedFilename(),screening:aa.suggestedFilename()}
   await page.close()
  }
  const page=await browser.newPage({viewport:{width:1080,height:685},offline:true,deviceScaleFactor:2})
  for(const [key,suffix] of [['en','en'],['zh-CN','zh']]){
   const source=path.resolve(__dirname,'../MolAstria-1.3/results/v13/comparison.'+key+'.svg')
   await page.goto(pathToFileURL(source).href)
   assert.equal(await page.locator('svg g').count(),12)
   await page.screenshot({path:path.resolve(__dirname,'../MolAstria-1.3/results/v13/comparison.'+key+'.png')})
   if(key==='en')await page.screenshot({path:path.join(results,'forest-en.png'),scale:'css'})
  }
  fs.writeFileSync(path.join(results,'browser.json'),JSON.stringify(evidence,null,2))
  console.log(evidence)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
