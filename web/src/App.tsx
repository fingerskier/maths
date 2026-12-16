import { createHashRouter, RouterProvider } from 'react-router';
import { Layout } from './components/Layout';
import { HubPage } from './pages/HubPage';
import { ByHandOverviewPage } from './pages/ByHandOverviewPage';
import { ByHandProblemPage } from './pages/ByHandProblemPage';
import { MentalOverviewPage } from './pages/MentalOverviewPage';
import { MentalPracticePage } from './pages/MentalPracticePage';
import { ReviewPage } from './pages/ReviewPage';
import { ProgressPage } from './pages/ProgressPage';

const router = createHashRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <HubPage /> },
      { path: 'by-hand', element: <ByHandOverviewPage /> },
      { path: 'by-hand/problem/:problemId', element: <ByHandProblemPage /> },
      { path: 'mental', element: <MentalOverviewPage /> },
      { path: 'mental/node/:nodeId', element: <MentalPracticePage /> },
      { path: 'mental/strategy', element: <MentalPracticePage strategyMode /> },
      { path: 'review', element: <ReviewPage /> },
      { path: 'progress', element: <ProgressPage /> },
    ],
  },
]);

export function App() {
  return <RouterProvider router={router} />;
}
