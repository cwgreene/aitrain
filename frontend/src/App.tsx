import React, { useState } from 'react';
import DrawingCanvas from './components/DrawingCanvas.tsx';
import './App.css';

const App: React.FC = () => {
  const [result, setResult] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scaledImage, setScaledImage] = useState<string | null>(null);
  const [originalImage, setOriginalImage] = useState<string | null>(null);

  const handleSubmit = async (imageData: string) => {
    setLoading(true);
    setError(null);
    setResult(null);
    setScaledImage(null);
    setOriginalImage(imageData);

    try {
      const response = await fetch('http://shardblade:5000/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ image: imageData }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      setResult(data.prediction || 'No prediction received');
      setScaledImage(data.scaled_image || null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>MNIST Digit Recognition</h1>
        <p>Draw a digit in the canvas below and click submit to get a prediction!</p>
      </header>
      
      <main className="App-main">
        <DrawingCanvas onSubmit={handleSubmit} />
        
        {loading && (
          <div className="loading">
            <p>Analyzing your drawing...</p>
          </div>
        )}
        
        {error && (
          <div className="error">
            <p>Error: {error}</p>
          </div>
        )}
        
        {result && (
          <div className="result">
            <h2>Prediction: {result}</h2>
            {originalImage && scaledImage && (
              <div className="image-comparison">
                <div className="image-container">
                  <h3>Original Drawing</h3>
                  <img src={originalImage} alt="Original drawing" className="comparison-image" />
                </div>
                <div className="image-container">
                  <h3>Model Input (28x28)</h3>
                  <img src={scaledImage} alt="Scaled input" className="comparison-image scaled" />
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
