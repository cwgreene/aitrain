import React, { useState, useEffect } from 'react';
import DrawingCanvas from '@/components/DrawingCanvas';
import SampleButtons from '@/components/SampleButtons';
import './PredictScreen.css';
import ProbabilitiesDisplay from '@/components/ProbabilitiesDisplay';

interface Model {
  id: number;
  name: string;
  path: string;
  description: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

interface ModelsResponse {
  models: Model[];
  total: number;
}

const PredictScreen: React.FC = () => {
  const [result, setResult] = useState<string | null>(null);
  const [probabilities, setProbabilities] = useState<number[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scaledImage, setScaledImage] = useState<string | null>(null);
  const [originalImage, setOriginalImage] = useState<string | null>(null);
  const [sampleImageData, setSampleImageData] = useState<string | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<number | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [usedModelName, setUsedModelName] = useState<string | null>(null);

  useEffect(() => {
    fetchModels();
  }, []);

  const fetchModels = async () => {
    try {
      setModelError(null);
      
      const response = await fetch('/api/models');
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data: ModelsResponse = await response.json();
      setModels(data.models);
      
      // Set default selected model to the active one, or first one if none active
      const activeModel = data.models.find(model => model.is_active);
      if (activeModel) {
        setSelectedModelId(activeModel.id);
      } else if (data.models.length > 0) {
        setSelectedModelId(data.models[0].id);
      }
    } catch (err) {
      setModelError(err instanceof Error ? err.message : 'Failed to fetch models');
    }
  };

  const handleSubmit = async (imageData: string) => {
    setLoading(true);
    setError(null);
    setResult(null);
    setProbabilities(null);
    setScaledImage(null);
    setOriginalImage(imageData);

    try {
      const requestBody: any = { image: imageData };
      if (selectedModelId !== null) {
        requestBody.model_id = selectedModelId;
      }

      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      setResult(data.prediction !== undefined ? data.prediction.toString() : 'No prediction received');
      setProbabilities(data.probabilities || null);
      setScaledImage(data.scaled_image || null);
      setUsedModelName(data.model_name || null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const handleSampleSelect = (imageData: string) => {
    setSampleImageData(imageData);
    // Clear previous results when selecting a new sample
    setResult(null);
    setProbabilities(null);
    setScaledImage(null);
    setOriginalImage(null);
    setError(null);
    setUsedModelName(null);
  };

  const handleModelChange = (modelId: number) => {
    setSelectedModelId(modelId);
    // Clear previous results when changing model
    setResult(null);
    setProbabilities(null);
    setScaledImage(null);
    setOriginalImage(null);
    setError(null);
    setUsedModelName(null);
  };

  return (
    <main className="App-main">
        <SampleButtons onSampleSelect={handleSampleSelect} />
        
        <div className="model-selection">
          <h3>Select Model</h3>
          {modelError && (
            <div className="model-error">
              <p>Error loading models: {modelError}</p>
              <button onClick={fetchModels} className="retry-button">Retry</button>
            </div>
          )}
          {!modelError && models.length > 0 && (
            <select 
              value={selectedModelId || ''} 
              onChange={(e) => handleModelChange(Number(e.target.value))}
              className="model-selector"
            >
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name} {model.is_active ? '(Active)' : ''}
                </option>
              ))}
            </select>
          )}
          {!modelError && models.length === 0 && (
            <p className="no-models">No models available</p>
          )}
        </div>
        
        <div className="main-content">
          <div className="input-section">
            <DrawingCanvas onSubmit={handleSubmit} externalImageData={sampleImageData} />
            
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
          </div>
          
          <div className="results-section">
            {result && (
              <div className="result">
                <h2>Prediction: {result}</h2>
                {usedModelName && <p className="model-used">Model used: {usedModelName}</p>}
                
                {probabilities && <ProbabilitiesDisplay probabilities={probabilities} originalImage={originalImage} />}
                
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
          </div>
        </div>
      </main>
  );
};

export default PredictScreen;