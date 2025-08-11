import React, { useState, useEffect } from 'react';
import './ExploreScreen.css';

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

const ExploreScreen: React.FC = () => {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModels();
  }, []);

  const fetchModels = async () => {
    try {
      setLoading(true);
      setError(null);
      
      const response = await fetch('/api/models');
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data: ModelsResponse = await response.json();
      setModels(data.models);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch models');
    } finally {
      setLoading(false);
    }
  };

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  return (
    <main className="App-main">
      <div className="explore-screen">
        <h2>Explore Models</h2>
        <p>Available machine learning models in the system</p>
        
        {loading && (
          <div className="loading">
            <p>Loading models...</p>
          </div>
        )}
        
        {error && (
          <div className="error">
            <p>Error: {error}</p>
            <button onClick={fetchModels} className="retry-button">
              Retry
            </button>
          </div>
        )}
        
        {!loading && !error && (
          <div className="models-container">
            <div className="models-summary">
              <p>Found {models.length} models</p>
            </div>
            
            {models.length === 0 ? (
              <div className="no-models">
                <p>No models found in the database.</p>
              </div>
            ) : (
              <div className="models-grid">
                {models.map((model) => (
                  <div key={model.id} className={`model-card ${model.is_active ? 'active' : ''}`}>
                    <div className="model-header">
                      <h3>{model.name}</h3>
                      {model.is_active && <span className="active-badge">Active</span>}
                    </div>
                    
                    <div className="model-details">
                      <p><strong>ID:</strong> {model.id}</p>
                      <p><strong>Description:</strong> {model.description || 'No description'}</p>
                      <p><strong>Path:</strong> <code>{model.path}</code></p>
                      <p><strong>Created:</strong> {formatDate(model.created_at)}</p>
                      <p><strong>Updated:</strong> {formatDate(model.updated_at)}</p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </main>
  );
};

export default ExploreScreen;