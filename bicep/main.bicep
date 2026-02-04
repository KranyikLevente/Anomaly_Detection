// --------------------------------------------------------
// AZURE INFRASTRUCTURE AS CODE (IaC) DEFINITION
// Deploy an Azure Container Instance (ACI) pulling from Azure Container Registry (ACR)
// --------------------------------------------------------

// 1. PARAMETERS
// Region selection based on latency and GDPR compliance requirements
param location string = 'francecentral'

// Unique identifier for resources (DNS requirements: lowercase, alphanum)
@minLength(5)
@maxLength(40)
param projectName string = 'anomalykranyFR' 

// 2. ARTIFACT STORAGE (Azure Container Registry)
resource containerRegistry 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: '${projectName}acr' 
  location: location
  sku: {
    name: 'Basic' // Cost-effective SKU for development/testing
  }
  properties: {
    // Enabled to allow ACI to pull images using simple username/password auth
    adminUserEnabled: true
  }
}

// 3. SERVERLESS COMPUTE (Azure Container Instance)
resource containerGroup 'Microsoft.ContainerInstance/containerGroups@2023-05-01' = {
  name: '${projectName}-container'
  location: location
  properties: {
    osType: 'Linux'
    restartPolicy: 'Always' // Ensures high availability for the API
    
    // Authentication: Automatically retrieve keys from the Registry defined above
    imageRegistryCredentials: [
      {
        server: containerRegistry.properties.loginServer
        username: containerRegistry.listCredentials().username
        password: containerRegistry.listCredentials().passwords[0].value
      }
    ]
    
    containers: [
      {
        name: 'anomaly-app'
        properties: {
          // Dynamic reference to the container image
          image: '${containerRegistry.properties.loginServer}/anomaly-detector:v1'
          ports: [
            {
              port: 8000 // Exposing FastAPI port
              protocol: 'TCP'
            }
          ]
          // Resource sizing based on inference profiling
          resources: {
            requests: {
              cpu: 1
              memoryInGB: 1
            }
          }
        }
      }
    ]
    
    // Networking Configuration
    ipAddress: {
      type: 'Public'
      ports: [
        {
          port: 8000
          protocol: 'TCP'
        }
      ]
      // Generates a public FQDN: http://<projectName>-app.<region>.azurecontainer.io
      dnsNameLabel: '${projectName}-app'
    }
  }
}

// 4. OUTPUTS
// Returns the direct link to the API Documentation (Swagger UI) for immediate testing
output appUrl string = 'http://${containerGroup.properties.ipAddress.dnsNameLabel}.${location}.azurecontainer.io:8000/docs'
