import next from "eslint-config-next/core-web-vitals";

const config = [...next, { ignores: [".next/**", "public/kit/**", "next-env.d.ts"] }];

export default config;
