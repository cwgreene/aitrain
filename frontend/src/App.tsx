import React, { useState } from 'react';
import DrawingCanvas from './components/DrawingCanvas.tsx';
import './App.css';

const App: React.FC = () => {
  const [result, setResult] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (imageData: string) => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('/api/predict', {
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
          </div>
        )}
      </main>
    </div>
  );
};

export default App;