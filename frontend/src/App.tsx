import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import PredictScreen from './PredictScreen';

const App: React.FC = () => {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<PredictScreen />} />
      </Routes>
    </Router>
  );
};

export default App;
