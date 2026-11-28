import Darwin
import ExpoModulesCore
import Foundation
import UIKit

public class KranskanTelemetryModule: Module {
  public func definition() -> ModuleDefinition {
    Name("KranskanTelemetry")

    AsyncFunction("readAsset") { (name: String) -> String in
      try String(contentsOf: self.assetURL(name), encoding: .utf8)
    }

    AsyncFunction("modelUri") { (name: String, _: Int) -> String in
      try self.assetURL(name).absoluteString
    }

    AsyncFunction("sample") { () -> [String: Any] in
      let device = UIDevice.current
      let wasMonitoring = device.isBatteryMonitoringEnabled
      device.isBatteryMonitoringEnabled = true
      defer { device.isBatteryMonitoringEnabled = wasMonitoring }
      let battery = device.batteryLevel
      let thermal: String
      switch ProcessInfo.processInfo.thermalState {
      case .nominal: thermal = "nominal"
      case .fair: thermal = "fair"
      case .serious: thermal = "serious"
      case .critical: thermal = "critical"
      @unknown default: thermal = "unknown"
      }
      return [
        "memoryBytes": (self.memoryFootprint().map { NSNumber(value: $0) } as Any?) ?? NSNull(),
        "memoryKind": "physicalFootprint",
        "batteryLevel": battery >= 0 ? NSNumber(value: battery) as Any : NSNull(),
        "batteryTemperatureC": NSNull(),
        "thermalState": thermal
      ]
    }.runOnQueue(.main)
  }

  private func assetURL(_ name: String) throws -> URL {
    let filename = name as NSString
    guard name.range(of: "^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$", options: .regularExpression) != nil,
          let url = Bundle.main.url(forResource: filename.deletingPathExtension, withExtension: filename.pathExtension) else {
      throw NSError(domain: "KranskanModels", code: 1, userInfo: [
        NSLocalizedDescriptionKey: "Missing bundled model asset: \(name)"
      ])
    }
    return url
  }

  private func memoryFootprint() -> UInt64? {
    var info = task_vm_info_data_t()
    let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
    var count = mach_msg_type_number_t(capacity)
    let result = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: capacity) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS ? info.phys_footprint : nil
  }
}
