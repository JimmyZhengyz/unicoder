import Foundation
import Vision
import CoreML
import ImageIO
let args=CommandLine.arguments
for line in try String(contentsOfFile:args[1],encoding:.utf8).split(separator:"\n") {
 autoreleasepool {
  let fields=line.split(separator:"\t")
  let file=URL(fileURLWithPath:String(fields[1]))
  let t=Date()
  do{
   let req=VNRecognizeTextRequest()
   req.recognitionLevel = .accurate
   req.recognitionLanguages=["en-US"]
   req.usesLanguageCorrection=false
   req.usesCPUOnly=true
   if #available(macOS 14.0, *) {
    for (stage,devices) in try req.supportedComputeStageDevices {
     guard let cpu=devices.first(where:{if case .cpu=$0{return true};return false}) else {fatalError("No CPU backend")}
     req.setComputeDevice(cpu,for:stage)
    }
   }
   req.minimumTextHeight=0.006
   let handler=VNImageRequestHandler(url:file,options:[:])
   try handler.perform([req])
   var result=[[String:Any]]()
   for x in req.results ?? [] {
    guard let v=x.topCandidates(1).first else{continue}
    let b=x.boundingBox
    result.append(["t":v.string,"p":v.confidence,"x":b.midX,"y":1-b.midY,"w":b.width,"h":b.height])
   }
   let row:[String:Any]=["id":String(fields[0]),"cpu":true,"revision":req.revision,"seconds":Date().timeIntervalSince(t),"lines":result]
   print(String(data:try JSONSerialization.data(withJSONObject:row,options:[.sortedKeys]),encoding:.utf8)!)
  } catch {
   print("{\"id\":\"\(fields[0])\",\"error\":true,\"lines\":[]}")
  }
  fflush(stdout)
 }
}

