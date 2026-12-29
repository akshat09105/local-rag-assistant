# Oracle Cloud par deploy

1. cloud.oracle.com par free account banayein.
2. Compute > Instances > Create: image **Ubuntu 24.04**, shape **VM.Standard.A1.Flex**, 2 OCPU, 12 GB,
   boot volume 50 GB, apni SSH key. "Always Free eligible" likha hona check karein.
3. VCN ki Security List me ingress TCP 80 aur 443 (source 0.0.0.0/0) jodein.
4. Domain ke DNS me `A` record: `api` -> server ka public IP.
5. `ssh ubuntu@<IP>` karke:

```bash
sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT
sudo netfilter-persistent save
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git
git clone https://github.com/akshat09105/local-rag-assistant.git
cd local-rag-assistant/deploy
sudo docker compose up -d ollama
sudo docker compose exec ollama ollama pull qwen2.5:3b
sudo docker compose exec ollama ollama pull nomic-embed-text
sudo docker compose up -d --build
```

6. Test:

```bash
curl -N https://api.akshat-gupta.in/chat -H 'Content-Type: application/json' -d '{"question":"What projects has Akshat built?"}'
```

7. Vercel project > Settings > Environment Variables: `VITE_CHAT_URL` = `https://api.akshat-gupta.in/chat`,
   phir redeploy. Iske bina website par chat button nahi dikhta.

Data badalne par: `data_public/about.md` edit, commit, push; server par `git pull && sudo docker compose up -d --build`.
