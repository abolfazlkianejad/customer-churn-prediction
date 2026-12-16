import { useState } from 'react';
import { Layout, type PageId } from './components/Layout';
import { ApiStatusPage } from './pages/ApiStatusPage';
import { BatchPredictionPage } from './pages/BatchPredictionPage';
import { CustomerPredictionPage } from './pages/CustomerPredictionPage';
import { ModelInfoPage } from './pages/ModelInfoPage';
import { OverviewPage } from './pages/OverviewPage';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');

  return (
    <Layout activePage={activePage} onSelectPage={setActivePage}>
      {activePage === 'overview' && <OverviewPage />}
      {activePage === 'status' && <ApiStatusPage />}
      {activePage === 'customer' && <CustomerPredictionPage />}
      {activePage === 'batch' && <BatchPredictionPage />}
      {activePage === 'model' && <ModelInfoPage />}
    </Layout>
  );
}
