import React, { useState } from 'react';
import PredictScreen from './screens/PredictScreen';
import SubmissionsScreen from './screens/SubmissionsScreen';
import TrainingScreen from './screens/TrainingScreen';
import ExploreScreen from './screens/ExploreScreen';
import './App.css';

type TabType = 'predict' | 'submissions' | 'training' | 'explore';

const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabType>('predict');

  return (
    <div className="App">
      <header className="App-header">
        <h1>MNIST Digit Recognition</h1>
        <p>Draw a digit in the canvas below and click submit to get a prediction!</p>
      </header>
      
      <nav className="tab-bar">
        <button
          className={`tab-button ${activeTab === 'predict' ? 'active' : ''}`}
          onClick={() => setActiveTab('predict')}
        >
          Predict
        </button>
        <button
          className={`tab-button ${activeTab === 'submissions' ? 'active' : ''}`}
          onClick={() => setActiveTab('submissions')}
        >
          Submissions
        </button>
        <button
          className={`tab-button ${activeTab === 'training' ? 'active' : ''}`}
          onClick={() => setActiveTab('training')}
        >
          Training
        </button>
        <button
          className={`tab-button ${activeTab === 'explore' ? 'active' : ''}`}
          onClick={() => setActiveTab('explore')}
        >
          Explore
        </button>
      </nav>

      {activeTab === 'predict' && <PredictScreen />}
      {activeTab === 'submissions' && <SubmissionsScreen />}
      {activeTab === 'training' && <TrainingScreen />}
      {activeTab === 'explore' && <ExploreScreen />}
    </div>
  );
};

export default App;
