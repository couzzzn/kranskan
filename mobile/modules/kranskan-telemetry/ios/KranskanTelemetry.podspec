Pod::Spec.new do |s|
  s.name           = 'KranskanTelemetry'
  s.version        = '1.0.0'
  s.summary        = 'Kranskan local model and performance instrumentation'
  s.description    = s.summary
  s.author         = 'Kranskan'
  s.homepage       = 'https://expo.dev'
  s.source         = { :path => '.' }
  s.platform       = :ios, '15.1'
  s.swift_version  = '5.9'
  s.static_framework = true
  s.dependency 'ExpoModulesCore'
  s.source_files = '**/*.swift'
end
