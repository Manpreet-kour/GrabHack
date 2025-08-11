# 🚀 Deploy Project Nova to Heroku

This guide will help you deploy your Project Nova Streamlit app to Heroku for free public access.

## 📋 Prerequisites

1. **GitHub Account** - Push your code to GitHub
2. **Heroku Account** - Sign up at [heroku.com](https://heroku.com)
3. **Heroku CLI** - Install from [devcenter.heroku.com/articles/heroku-cli](https://devcenter.heroku.com/articles/heroku-cli)

## 🔧 Step-by-Step Deployment

### 1. Push Code to GitHub

```bash
# Initialize git repository
git init
git add .
git commit -m "Initial commit: Project Nova Streamlit App"

# Create GitHub repository and push
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

### 2. Deploy to Heroku

#### Option A: Using Heroku CLI (Recommended)

```bash
# Login to Heroku
heroku login

# Create Heroku app
heroku create your-app-name

# Set buildpack
heroku buildpacks:set heroku/python

# Deploy
git push heroku main

# Open your app
heroku open
```

#### Option B: Using Heroku Dashboard

1. Go to [dashboard.heroku.com](https://dashboard.heroku.com)
2. Click "New" → "Create new app"
3. Choose app name and region
4. Go to "Deploy" tab
5. Connect to your GitHub repository
6. Click "Deploy Branch"

### 3. Environment Variables (Optional)

```bash
# Set any environment variables if needed
heroku config:set VARIABLE_NAME=value
```

## 🌐 Access Your App

After deployment, your app will be available at:
- **URL:** `https://your-app-name.herokuapp.com`
- **Status:** Check with `heroku logs --tail`

## 🔍 Troubleshooting

### Common Issues:

1. **Build Failures:**
   ```bash
   heroku logs --tail
   ```

2. **Package Conflicts:**
   - Check `requirements.txt` versions
   - Ensure Python version compatibility

3. **Memory Issues:**
   - Upgrade to paid dyno if needed
   - Optimize app memory usage

### Useful Commands:

```bash
# View logs
heroku logs --tail

# Restart app
heroku restart

# Check app status
heroku ps

# Open app
heroku open
```

## 📱 App Features After Deployment

✅ **Public Web Access** - Anyone can use your app  
✅ **24/7 Availability** - Runs continuously on Heroku  
✅ **Scalable** - Handles multiple users  
✅ **Professional URL** - `https://your-app-name.herokuapp.com`  

## 🎯 Next Steps

1. **Custom Domain** - Add your own domain name
2. **Monitoring** - Set up Heroku add-ons for monitoring
3. **CI/CD** - Automate deployments with GitHub Actions

## 💡 Tips

- **Free Tier:** Heroku free tier is discontinued, but paid plans start at $7/month
- **Performance:** First load might be slow due to cold start
- **Updates:** Push to GitHub to trigger automatic redeployment
- **Backup:** Keep local copy of your code

---

**Need Help?** Check [Heroku Dev Center](https://devcenter.heroku.com/) or [Streamlit Documentation](https://docs.streamlit.io/)
