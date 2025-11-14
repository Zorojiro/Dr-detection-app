import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'dart:io';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MainApp(camera: cameras.first));
}

class MainApp extends StatelessWidget {
  final CameraDescription camera;

  const MainApp({super.key, required this.camera});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'DR Detection',
      theme: ThemeData(primarySwatch: Colors.blue, brightness: Brightness.dark),
      home: DRDetectionPage(camera: camera),
    );
  }
}

class DRDetectionPage extends StatefulWidget {
  final CameraDescription camera;

  const DRDetectionPage({super.key, required this.camera});

  @override
  State<DRDetectionPage> createState() => _DRDetectionPageState();
}

class _DRDetectionPageState extends State<DRDetectionPage> {
  late CameraController _controller;
  late Interpreter _interpreter;
  List<String> _labels = [];
  bool _isModelLoaded = false;
  String _prediction = '';
  double _confidence = 0.0;
  bool _isProcessing = false;
  File? _capturedImage;
  final ImagePicker _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    _initializeCamera();
    _loadModel();
    _loadLabels();
  }

  Future<void> _initializeCamera() async {
    _controller = CameraController(
      widget.camera,
      ResolutionPreset.medium,
      enableAudio: false,
    );

    await _controller.initialize();
    if (mounted) {
      setState(() {});
    }
  }

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('model/modelUltra.tflite');
      setState(() {
        _isModelLoaded = true;
      });
      print('Model loaded successfully');
    } catch (e) {
      print('Error loading model: $e');
    }
  }

  Future<void> _loadLabels() async {
    try {
      final labelsData = await rootBundle.loadString('model/labels.txt');
      _labels = labelsData
          .split('\n')
          .where((label) => label.isNotEmpty)
          .toList();
      print('Labels loaded: $_labels');
    } catch (e) {
      print('Error loading labels: $e');
    }
  }

  Future<void> _uploadAndPredict() async {
    if (_isProcessing || !_isModelLoaded) return;

    setState(() {
      _isProcessing = true;
    });

    try {
      final XFile? pickedFile = await _picker.pickImage(
        source: ImageSource.gallery,
      );

      if (pickedFile == null) {
        setState(() {
          _isProcessing = false;
        });
        return;
      }

      final bytes = await pickedFile.readAsBytes();
      _capturedImage = File(pickedFile.path);

      await _predictFromBytes(bytes);
    } catch (e) {
      print('Error during upload: $e');
      setState(() {
        _isProcessing = false;
        _prediction = 'Error: $e';
        _confidence = 0.0;
      });
    }
  }

  Future<void> _captureAndPredict() async {
    if (!_controller.value.isInitialized || _isProcessing || !_isModelLoaded) {
      return;
    }

    setState(() {
      _isProcessing = true;
    });

    try {
      final image = await _controller.takePicture();
      final bytes = await image.readAsBytes();
      _capturedImage = File(image.path);

      // Decode and preprocess image
      img.Image? originalImage = img.decodeImage(bytes);
      if (originalImage == null) {
        throw Exception('Failed to decode image');
      }

      // Resize to 224x224 as per model requirement
      img.Image resizedImage = img.copyResize(
        originalImage,
        width: 224,
        height: 224,
      );

      // Convert to input tensor (normalize to 0-1)
      var input = List.generate(
        224,
        (y) => List.generate(224, (x) {
          final pixel = resizedImage.getPixel(x, y);
          return [
            pixel.r / 255.0, // Red channel
            pixel.g / 255.0, // Green channel
            pixel.b / 255.0, // Blue channel
          ];
        }),
      );

      // Prepare output tensor (5 classes)
      var output = [List.filled(5, 0.0)];

      // Run inference
      _interpreter.run([input], output);

      // Get prediction
      List<double> probabilities = output[0].cast<double>();
      int maxIndex = 0;
      double maxProb = probabilities[0];

      for (int i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > maxProb) {
          maxProb = probabilities[i];
          maxIndex = i;
        }
      }

      setState(() {
        _prediction = maxIndex < _labels.length ? _labels[maxIndex] : 'Unknown';
        _confidence = maxProb * 100;
        _isProcessing = false;
      });
    } catch (e) {
      print('Error during prediction: $e');
      setState(() {
        _isProcessing = false;
        _prediction = 'Error: $e';
        _confidence = 0.0;
      });
    }
  }

  Future<void> _predictFromBytes(List<int> bytes) async {
    // Decode and preprocess image
    img.Image? originalImage = img.decodeImage(bytes);
    if (originalImage == null) {
      throw Exception('Failed to decode image');
    }

    // Resize to 224x224 as per model requirement
    img.Image resizedImage = img.copyResize(
      originalImage,
      width: 224,
      height: 224,
    );

    // Convert to input tensor (normalize to 0-1)
    var input = List.generate(
      224,
      (y) => List.generate(224, (x) {
        final pixel = resizedImage.getPixel(x, y);
        return [
          pixel.r / 255.0, // Red channel
          pixel.g / 255.0, // Green channel
          pixel.b / 255.0, // Blue channel
        ];
      }),
    );

    // Prepare output tensor (5 classes)
    var output = [List.filled(5, 0.0)];

    // Run inference
    _interpreter.run([input], output);

    // Get prediction
    List<double> probabilities = output[0].cast<double>();
    int maxIndex = 0;
    double maxProb = probabilities[0];

    for (int i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > maxProb) {
        maxProb = probabilities[i];
        maxIndex = i;
      }
    }

    setState(() {
      _prediction = maxIndex < _labels.length ? _labels[maxIndex] : 'Unknown';
      _confidence = maxProb * 100;
      _isProcessing = false;
    });
  }

  void _reset() {
    setState(() {
      _capturedImage = null;
      _prediction = '';
      _confidence = 0.0;
    });
  }

  @override
  void dispose() {
    _controller.dispose();
    _interpreter.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_controller.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Diabetic Retinopathy Detection'),
        centerTitle: true,
      ),
      body: Column(
        children: [
          Expanded(
            flex: 3,
            child: Container(
              width: double.infinity,
              color: Colors.black,
              child: _capturedImage != null
                  ? Image.file(
                      _capturedImage!,
                      fit: BoxFit.contain,
                    )
                  : CameraPreview(_controller),
            ),
          ),
          Expanded(
            flex: 2,
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(20),
              color: Colors.black87,
              child: SingleChildScrollView(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    if (_prediction.isNotEmpty) ...[
                      Text(
                        'Prediction:',
                        style: TextStyle(fontSize: 18, color: Colors.grey[400]),
                      ),
                      const SizedBox(height: 10),
                      Text(
                        _prediction,
                        style: TextStyle(
                          fontSize: 28,
                          fontWeight: FontWeight.bold,
                          color: _getColorForPrediction(_prediction),
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 10),
                      Text(
                        'Confidence: ${_confidence.toStringAsFixed(1)}%',
                        style: TextStyle(fontSize: 20, color: Colors.grey[300]),
                      ),
                    ] else ...[
                      Text(
                        'Tap the button to analyze',
                        style: TextStyle(fontSize: 18, color: Colors.grey[400]),
                      ),
                    ],
                    const SizedBox(height: 20),
                    if (_capturedImage == null) ..[
                      Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          ElevatedButton(
                            onPressed: _isProcessing ? null : _captureAndPredict,
                            style: ElevatedButton.styleFrom(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 30,
                                vertical: 15,
                              ),
                              backgroundColor: Colors.blue,
                              disabledBackgroundColor: Colors.grey,
                            ),
                            child: _isProcessing
                                ? const SizedBox(
                                    width: 20,
                                    height: 20,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                      color: Colors.white,
                                    ),
                                  )
                                : const Text(
                                    'Capture',
                                    style: TextStyle(fontSize: 16),
                                  ),
                          ),
                          const SizedBox(width: 10),
                          ElevatedButton(
                            onPressed: _isProcessing ? null : _uploadAndPredict,
                            style: ElevatedButton.styleFrom(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 30,
                                vertical: 15,
                              ),
                              backgroundColor: Colors.green,
                              disabledBackgroundColor: Colors.grey,
                            ),
                            child: const Text(
                              'Upload',
                              style: TextStyle(fontSize: 16),
                            ),
                          ),
                        ],
                      ),
                    ] else ..[
                      ElevatedButton(
                        onPressed: _reset,
                        style: ElevatedButton.styleFrom(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 40,
                            vertical: 15,
                          ),
                          backgroundColor: Colors.orange,
                        ),
                        child: const Text(
                          'Reset',
                          style: TextStyle(fontSize: 18),
                        ),
                      ),
                    ],
                    const SizedBox(height: 10),
                    if (!_isModelLoaded)
                      Text(
                        'Loading model...',
                        style: TextStyle(color: Colors.orange[300]),
                      ),
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Color _getColorForPrediction(String prediction) {
    if (prediction.contains('No DR')) return Colors.green;
    if (prediction.contains('Mild')) return Colors.yellow;
    if (prediction.contains('Moderate')) return Colors.orange;
    if (prediction.contains('Severe')) return Colors.deepOrange;
    if (prediction.contains('Proliferative')) return Colors.red;
    return Colors.white;
  }
}
