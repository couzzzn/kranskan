const contract = require('./assets/models/model_contract.json');

module.exports = {
  expo: {
    name: 'Kranskan',
    slug: 'kranskan',
    version: '1.0.0',
    orientation: 'default',
    newArchEnabled: false,
    updates: { enabled: false },
    locales: {
      pl: {
        ios: {
          NSCameraUsageDescription:
            'Kranskan używa kamery do rozpoznawania znaków drogowych na tym urządzeniu.',
        },
        android: { app_name: 'Kranskan' },
      },
    },
    ios: {
      bundleIdentifier: 'com.kranskan.mobile',
      infoPlist: {
        NSCameraUsageDescription:
          'Kranskan uses the camera to recognize road signs on this device.',
        CFBundleLocalizations: ['en', 'pl'],
      },
    },
    android: {
      package: 'com.kranskan.mobile',
      allowBackup: false,
      edgeToEdgeEnabled: true,
      permissions: ['android.permission.CAMERA'],
      blockedPermissions: [
        'android.permission.INTERNET',
        'android.permission.ACCESS_NETWORK_STATE',
        'android.permission.ACCESS_WIFI_STATE',
        'android.permission.RECORD_AUDIO',
        'android.permission.READ_EXTERNAL_STORAGE',
        'android.permission.WRITE_EXTERNAL_STORAGE',
        'android.permission.SYSTEM_ALERT_WINDOW',
        'android.permission.VIBRATE',
        'android.permission.WAKE_LOCK',
      ],
    },
    plugins: [
      './plugins/with-debug-network',
      [
        'react-native-vision-camera',
        {
          cameraPermissionText: 'Kranskan uses the camera to recognize road signs on this device.',
        },
      ],
      ['react-native-fast-tflite', { enableCoreMLDelegate: true, enableAndroidGpuLibraries: true }],
      [
        './plugins/with-model-assets',
        {
          names: [
            'model_contract.json',
            contract.classifier.labels_file,
            contract.detector.file,
            contract.classifier.file,
            contract.classifier.file_int8,
          ],
        },
      ],
    ],
  },
};
