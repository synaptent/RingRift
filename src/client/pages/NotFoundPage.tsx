import { useLocation } from 'react-router-dom';
import Layout from '../components/Layout';
import { ButtonLink } from '../components/ui/ButtonLink';

export default function NotFoundPage() {
  const location = useLocation();

  return (
    <Layout>
      <h1 className="text-4xl leading-none font-extrabold sm:text-5xl">
        There is no page at this address
      </h1>
      <p className="mt-4 mb-6 max-w-[60ch] break-words text-soft">
        We looked for {location.pathname}. Check the link, or start from the home page.
      </p>
      <div className="flex flex-wrap gap-3">
        <ButtonLink to="/">Go to the home page</ButtonLink>
        <ButtonLink to="/sandbox" variant="secondary">
          Start a game
        </ButtonLink>
      </div>
    </Layout>
  );
}
