const path = require('node:path');
const { AndroidConfig, withDangerousMod } = require('expo/config-plugins');

module.exports = function withDebugNetwork(config) {
  return withDangerousMod(config, [
    'android',
    async (mod) => {
      const manifestPath = path.join(
        mod.modRequest.platformProjectRoot,
        'app/src/debug/AndroidManifest.xml',
      );
      const xml = await AndroidConfig.Manifest.readAndroidManifestAsync(manifestPath);
      // The main manifest blocks runtime network access. Debug can reach Metro.
      xml.manifest['uses-permission'] = [{ $: { 'android:name': 'android.permission.INTERNET' } }];
      await AndroidConfig.Manifest.writeAndroidManifestAsync(manifestPath, xml);
      return mod;
    },
  ]);
};
