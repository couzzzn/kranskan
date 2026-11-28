package expo.modules.kranskantelemetry

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File

class KranskanTelemetryModule : Module() {
  private val context
    get() = requireNotNull(appContext.reactContext) { "Application context is unavailable" }

  override fun definition() = ModuleDefinition {
    Name("KranskanTelemetry")

    AsyncFunction("readAsset") { name: String ->
      validateName(name)
      context.assets.open(name).bufferedReader(Charsets.UTF_8).use { it.readText() }
    }

    AsyncFunction("modelUri") { name: String, version: Int ->
      validateName(name)
      val folder = File(context.cacheDir, "kranskan-models")
      check(folder.isDirectory || folder.mkdirs() || folder.isDirectory) { "Could not create the model cache" }
      val target = File(folder, "${version}_$name")
      if (!target.exists()) {
        val partial = File.createTempFile("model-", ".part", folder)
        try {
          context.assets.open(name).use { input ->
            partial.outputStream().use { output -> input.copyTo(output) }
          }
          check(partial.renameTo(target) || target.exists()) { "Could not cache $name" }
        } finally {
          partial.delete()
        }
      }
      Uri.fromFile(target).toString()
    }

    AsyncFunction("sample") {
      val memory = Debug.MemoryInfo()
      Debug.getMemoryInfo(memory)
      val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
      val level = battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
      val scale = battery?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
      val temperature = battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
      val thermal = if (Build.VERSION.SDK_INT >= 29) {
        when ((context.getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus) {
          0 -> "nominal"
          1 -> "light"
          2 -> "moderate"
          3 -> "severe"
          4 -> "critical"
          5 -> "emergency"
          6 -> "shutdown"
          else -> null
        }
      } else null
      mapOf<String, Any?>(
        "memoryBytes" to memory.totalPss.toLong() * 1024L,
        "memoryKind" to "pss",
        "batteryLevel" to if (level >= 0 && scale > 0) level.toDouble() / scale else null,
        "batteryTemperatureC" to temperature?.takeIf { it != Int.MIN_VALUE }?.div(10.0),
        "thermalState" to thermal,
      )
    }
  }

  private fun validateName(name: String) {
    require(Regex("^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$").matches(name)) { "Invalid bundled asset name" }
  }
}
